// Standalone UIKit receiver, based on the PHYSICAL-TRANSFER-20261013 helper.
// Keep UIKit sample time, callback entry, draw request and native pixels distinct.
#import <UIKit/UIKit.h>
#import <QuartzCore/QuartzCore.h>
#import <Metal/Metal.h>
#import "TimelineClock.h"
#if TIMELINE_PIP_CLOCK
#import "PipClock.h"
#endif
#if TIMELINE_BROADCAST_PICKER
#import <ReplayKit/ReplayKit.h>
#endif
#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>

static NSString *arg(NSString *key) {
    NSArray *args = NSProcessInfo.processInfo.arguments;
    NSUInteger i = [args indexOfObject:key];
    return i != NSNotFound && i+1 < args.count ? args[i+1] : nil;
}

static BOOL validRun(NSString *run) {
    NSCharacterSet *allowed=[NSCharacterSet characterSetWithCharactersInString:
        @"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"];
    return run.length>0 && run.length<=64 && [run rangeOfCharacterFromSet:allowed.invertedSet].location==NSNotFound;
}

#if TIMELINE_BROADCAST_PICKER
static BOOL privateHex(NSString *value) {
    NSCharacterSet *hex=[NSCharacterSet characterSetWithCharactersInString:@"0123456789abcdef"];
    return value.length==48 && [value rangeOfCharacterFromSet:hex.invertedSet].location==NSNotFound;
}

static NSDictionary *markerRequest(NSURL *url, NSString *nonce) {
    NSString *raw=url.absoluteString;
    if (!nonce || raw.length>256 || ![raw hasPrefix:@"trueskate-timeline://marker/start?"] ||
        [raw containsString:@"%"]) return nil;
    NSURLComponents *parts=[NSURLComponents componentsWithURL:url resolvingAgainstBaseURL:NO];
    if (parts.fragment || parts.queryItems.count!=3) return nil;
    NSMutableDictionary *fields=[NSMutableDictionary new];
    for (NSURLQueryItem *item in parts.queryItems) {
        if (!item.value || fields[item.name]) return nil;
        fields[item.name]=item.value;
    }
    if (![fields[@"nonce"] isEqualToString:nonce] || !validRun(fields[@"run"]) || !privateHex(fields[@"token"])) return nil;
    return fields;
}
#endif

static NSString *phaseName(UITouchPhase p) {
    switch (p) {
        case UITouchPhaseBegan: return @"began";
        case UITouchPhaseMoved: return @"moved";
        case UITouchPhaseStationary: return @"stationary";
        case UITouchPhaseEnded: return @"ended";
        case UITouchPhaseCancelled: return @"cancelled";
        default: return @"unknown";
    }
}

@interface TimelineLog : NSObject
@property(nonatomic, readonly) NSString *run;
- (instancetype)initWithRun:(NSString *)run error:(NSString **)error;
- (void)row:(NSDictionary *)row;
@end

@implementation TimelineLog {
    dispatch_queue_t _writer;
    FILE *_out;
}
- (instancetype)initWithRun:(NSString *)run error:(NSString **)error {
    if ((self=[super init])) {
        _run=[run copy];
        NSURL *docs = [NSFileManager.defaultManager URLsForDirectory:NSDocumentDirectory
                                                          inDomains:NSUserDomainMask].firstObject;
        NSString *name=[NSString stringWithFormat:@"timeline-%@.jsonl",run];
        NSURL *path=[docs URLByAppendingPathComponent:name];
        int fd=open(path.fileSystemRepresentation,O_WRONLY|O_CREAT|O_EXCL,0600);
        if (fd<0) { *error=[NSString stringWithFormat:@"Run file unavailable (%d). Use a fresh run ID.",errno]; return nil; }
        _out=fdopen(fd,"w");
        if (!_out) { close(fd); *error=@"Could not open the run log."; return nil; }
        _writer=dispatch_queue_create("timeline.log",DISPATCH_QUEUE_SERIAL);
    }
    return self;
}
- (void)row:(NSDictionary *)row {
    dispatch_async(_writer,^{
        @autoreleasepool {
            NSMutableDictionary *entry=[row mutableCopy]; entry[@"run"]=self->_run;
            NSData *data=[NSJSONSerialization dataWithJSONObject:entry options:0 error:NULL];
            if (!data || fwrite(data.bytes,1,data.length,self->_out)!=data.length ||
                fputc('\n',self->_out)==EOF || fflush(self->_out)!=0)
                NSLog(@"Timeline log write failed.");
        }
    });
}
@end

@interface TimelineView : UIView
@property(nonatomic,strong) TimelineLog *log;
@property(nonatomic,copy) NSString *status;
@property(nonatomic,strong) CADisplayLink *link;
@end

@implementation TimelineView {
    NSMapTable<UITouch *,NSNumber *> *_ids;
    NSMutableDictionary<NSNumber *,NSMutableSet *> *_seen;
    NSMutableDictionary<NSNumber *,NSValue *> *_positions;
    NSUInteger _nextID, _callbackID, _frameID;
    CAMetalLayer *_marker;
    id<MTLCommandQueue> _queue;
}
- (BOOL)canBecomeFirstResponder { return YES; }
- (UIEditingInteractionConfiguration)editingInteractionConfiguration {
    return UIEditingInteractionConfigurationNone;
}
- (instancetype)initWithFrame:(CGRect)frame {
    if ((self=[super initWithFrame:frame])) {
        self.multipleTouchEnabled=YES; self.opaque=YES;
        _ids=[NSMapTable weakToStrongObjectsMapTable]; _seen=[NSMutableDictionary new];
        _positions=[NSMutableDictionary new];
        if ([NSProcessInfo.processInfo.arguments containsObject:@"--timeline-metal"]) {
            id<MTLDevice> device=MTLCreateSystemDefaultDevice();
            if (device) {
                _marker=[CAMetalLayer layer];
                _marker.device=device;
                _marker.pixelFormat=MTLPixelFormatBGRA8Unorm;
                _marker.framebufferOnly=NO;
                _marker.drawableSize=CGSizeMake(144,8);
                _queue=[device newCommandQueue];
                [self.layer addSublayer:_marker];
            }
        }
    }
    return self;
}
- (void)layoutSubviews {
    [super layoutSubviews];
    CGSize s=self.bounds.size;
    if (_marker) {
        [CATransaction begin];
        [CATransaction setDisableActions:YES];
        CGFloat markerY=.12;
#if TIMELINE_PIP_MEDIA
        if ([NSProcessInfo.processInfo.arguments containsObject:@"--timeline-pip-clock"]) markerY=.72;
#endif
        _marker.frame=CGRectMake(s.width/20,s.height*markerY,s.width*.9,s.width*.075);
        _marker.drawableSize=CGSizeMake(144,8);
        [CATransaction commit];
    }
    [self.log row:@{@"kind":@"geometry",@"width":@(s.width),@"height":@(s.height),
#if TIMELINE_PIP_MEDIA
        @"marker_top_fraction":@(s.height>0 && _marker ? _marker.frame.origin.y/s.height : .12),
#endif
        @"scale":@(self.window.screen.scale),@"uptime_s":@(NSProcessInfo.processInfo.systemUptime)}];
}
- (void)tick:(CADisplayLink *)link {
    ++_frameID;
#if TIMELINE_PACED_MARKERS
    // Place the earliest display time between two refreshes. This avoids queue
    // depth deciding which of two refreshes first displays the calibration tag.
    CFTimeInterval requestedTime = link.targetTimestamp + 1.5 * link.duration;
#endif
    if (_marker && self.log) {
        NSUInteger frame=_frameID;
        id<CAMetalDrawable> drawable=[_marker nextDrawable];
        if (drawable) {
            const NSUInteger stride=768;
            id<MTLBuffer> pixels=[_marker.device newBufferWithLength:stride*8 options:MTLResourceStorageModeShared];
            if (pixels) {
                for (NSUInteger y=0;y<8;y++) {
                    uint32_t *row=(uint32_t *)((uint8_t *)pixels.contents+y*stride);
                    for (NSUInteger x=0;x<144;x++) {
                        NSUInteger i=x/8;
                        BOOL white=i==0 || (i<=16 && ((frame>>(i-1))&1));
                        row[x]=white?0xffffffff:0xff000000;
                    }
                }
                id<MTLCommandBuffer> command=[_queue commandBuffer];
                id<MTLBlitCommandEncoder> blit=[command blitCommandEncoder];
                [blit copyFromBuffer:pixels sourceOffset:0 sourceBytesPerRow:stride sourceBytesPerImage:stride*8
                          sourceSize:MTLSizeMake(144,8,1) toTexture:drawable.texture destinationSlice:0
                    destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
                [blit endEncoding];
                TimelineLog *log=self.log;
                [drawable addPresentedHandler:^(id<MTLDrawable> done) {
                    [log row:@{@"kind":@"presented",@"frame_id":@(frame),@"presented_uptime_s":@(done.presentedTime)}];
                }];
#if TIMELINE_PACED_MARKERS
                [command presentDrawable:drawable atTime:requestedTime];
#else
                [command presentDrawable:drawable];
#endif
                [command commit];
            }
        }
    }
    [self.log row:@{@"kind":@"display_request",@"frame_id":@(_frameID),@"callback_id":@(_callbackID),
        @"link_timestamp_s":@(link.timestamp),@"link_target_s":@(link.targetTimestamp),
#if TIMELINE_PACED_MARKERS
        @"requested_presentation_s":@(requestedTime), @"display_period_s":@(link.duration),
#endif
        @"uptime_s":@(NSProcessInfo.processInfo.systemUptime)}];
    [self setNeedsDisplay];
}
- (void)drawRect:(CGRect)rect {
    [[UIColor colorWithWhite:.16 alpha:1] setFill]; UIRectFill(rect);
    // White start cell plus 16 binary cells and a stop cell, left-to-right LSB first.
    CGFloat w=self.bounds.size.width, cell=w/20;
    for (int i=0;!_marker && i<18;i++) {
        BOOL white=i==0 || (i<=16 && ((_frameID>>(i-1))&1));
        [(white?UIColor.whiteColor:UIColor.blackColor) setFill];
        UIRectFill(CGRectMake(cell*(1+i),self.bounds.size.height*.12,cell,cell*1.5));
    }
    NSDictionary *style=@{NSFontAttributeName:[UIFont systemFontOfSize:16],NSForegroundColorAttributeName:UIColor.whiteColor};
    [self.status drawInRect:CGRectMake(12,self.bounds.size.height*.04,w-24,44) withAttributes:style];
    [UIColor.whiteColor setFill];
    for (NSValue *value in _positions.allValues) {
        CGPoint q=value.CGPointValue;
        [[UIBezierPath bezierPathWithOvalInRect:CGRectMake(q.x-10,q.y-10,20,20)] fill];
    }
    [self.log row:@{@"kind":@"draw",@"frame_id":@(_frameID),@"callback_id":@(_callbackID),
                    @"uptime_s":@(NSProcessInfo.processInfo.systemUptime)}];
}
- (void)record:(NSSet<UITouch *> *)touches event:(UIEvent *)event at:(double)entry {
    if (!self.log) return;
    NSUInteger cb=++_callbackID;
    for (UITouch *touch in touches) {
        NSNumber *tid=[_ids objectForKey:touch];
        if (!tid) {
            tid=@(++_nextID); [_ids setObject:tid forKey:touch]; _seen[tid]=[NSMutableSet new];
        }
        NSArray<UITouch *> *coalesced=[event coalescedTouchesForTouch:touch] ?: @[];
        // UIKit normally repeats the main touch as the final coalesced sample.
        // Deduplicate exact tuples only, preserving phase changes at the same time.
        for (NSUInteger i=0;i<=coalesced.count;i++) {
            BOOL main=i==coalesced.count;
            UITouch *sample=main?touch:coalesced[i];
            CGPoint q=[sample locationInView:self];
            NSString *phase=phaseName(sample.phase);
            NSArray *key=@[@(sample.timestamp),@(q.x),@(q.y),phase,@(sample.type)];
            if ([_seen[tid] containsObject:key]) continue;
            [_seen[tid] addObject:key];
            if (i+1==coalesced.count && sample.timestamp==touch.timestamp &&
                sample.phase==touch.phase && CGPointEqualToPoint(q,[touch locationInView:self]))
                main=YES;
            [self.log row:@{@"kind":@"touch",@"contact_id":tid,@"phase":phase,
                @"x":@(q.x/self.bounds.size.width),@"y":@(q.y/self.bounds.size.height),
                @"x_pt":@(q.x),@"y_pt":@(q.y),@"touch_type":@(sample.type),
                @"sample_uptime_s":@(sample.timestamp),@"callback_uptime_s":@(entry),
                @"callback_id":@(cb),@"point_role":main?@"main":@"coalesced"}];
        }
        if (touch.phase==UITouchPhaseEnded || touch.phase==UITouchPhaseCancelled) {
            [_positions removeObjectForKey:tid]; [_seen removeObjectForKey:tid]; [_ids removeObjectForKey:touch];
        } else {
            _positions[tid]=[NSValue valueWithCGPoint:[touch locationInView:self]];
        }
    }
    [self setNeedsDisplay];
}
- (void)touchesBegan:(NSSet *)t withEvent:(UIEvent *)e { [self record:t event:e at:NSProcessInfo.processInfo.systemUptime]; }
- (void)touchesMoved:(NSSet *)t withEvent:(UIEvent *)e { [self record:t event:e at:NSProcessInfo.processInfo.systemUptime]; }
- (void)touchesEnded:(NSSet *)t withEvent:(UIEvent *)e { [self record:t event:e at:NSProcessInfo.processInfo.systemUptime]; }
- (void)touchesCancelled:(NSSet *)t withEvent:(UIEvent *)e { [self record:t event:e at:NSProcessInfo.processInfo.systemUptime]; }
@end

@interface TimelineController : UIViewController
@end
@implementation TimelineController
- (UIEditingInteractionConfiguration)editingInteractionConfiguration {
    return UIEditingInteractionConfigurationNone;
}
- (BOOL)prefersStatusBarHidden { return YES; }
- (BOOL)prefersHomeIndicatorAutoHidden { return YES; }
@end
@interface App : UIResponder<UIApplicationDelegate>
@property(nonatomic,strong) UIWindow *window;
@property(nonatomic,strong) TimelineClock *clock;
@property(nonatomic,strong) TimelineView *receiver;
@property(nonatomic) BOOL presentsBroadcastPicker;
@property(nonatomic) BOOL timelineActive;
#if TIMELINE_PIP_CLOCK
@property(nonatomic,strong) PipClock *pipClock;
@property(nonatomic) BOOL pipWasBackgrounded;
#endif
#if TIMELINE_BROADCAST_PICKER
@property(nonatomic,copy) NSString *pickerNonce;
@property(nonatomic,copy) NSString *pendingRun;
@property(nonatomic,copy) NSString *pendingToken;
#endif
@end
@implementation App
- (BOOL)application:(UIApplication *)application didFinishLaunchingWithOptions:(NSDictionary *)options {
    NSString *run=arg(@"--timeline-run"), *token=arg(@"--timeline-token");
    self.window=[[UIWindow alloc] initWithFrame:UIScreen.mainScreen.bounds];
#if TIMELINE_BROADCAST_PICKER
    if (!run) {
        TimelineController *vc=[TimelineController new];
        [self configurePickerForLaunch:options];
        vc.overrideUserInterfaceStyle=UIUserInterfaceStyleLight;
        vc.view.backgroundColor=UIColor.systemBackgroundColor;
        UILabel *instruction=[UILabel new];
        instruction.text=@"Tap the circle, then Start Broadcast.";
        instruction.textAlignment=NSTextAlignmentCenter;
        instruction.numberOfLines=0;
        instruction.font=[UIFont preferredFontForTextStyle:UIFontTextStyleHeadline];
        UILabel *next=[UILabel new];
        next.text=@"After the countdown, leave XR2 as it is. The rig will open True Skate automatically.";
        next.textAlignment=NSTextAlignmentCenter;
        next.numberOfLines=0;
        next.textColor=UIColor.secondaryLabelColor;
        next.font=[UIFont preferredFontForTextStyle:UIFontTextStyleBody];
        RPSystemBroadcastPickerView *picker=[[RPSystemBroadcastPickerView alloc] initWithFrame:CGRectMake(0,0,64,64)];
        picker.preferredExtension=[NSBundle.mainBundle.bundleIdentifier stringByAppendingString:@".FrameWitness"];
        picker.showsMicrophoneButton=NO;
        // The system recording glyph stays black on XR2 even when its host is dark.
        picker.overrideUserInterfaceStyle=UIUserInterfaceStyleLight;
        picker.backgroundColor=UIColor.whiteColor;
        picker.tintColor=UIColor.blackColor;
        picker.layer.cornerRadius=12;
        picker.clipsToBounds=YES;
        UIStackView *stack=[[UIStackView alloc] initWithArrangedSubviews:@[instruction,picker,next]];
        stack.axis=UILayoutConstraintAxisVertical;
        stack.alignment=UIStackViewAlignmentCenter;
        stack.spacing=16;
        stack.translatesAutoresizingMaskIntoConstraints=NO;
        [vc.view addSubview:stack];
        [NSLayoutConstraint activateConstraints:@[
            [stack.leadingAnchor constraintEqualToAnchor:vc.view.safeAreaLayoutGuide.leadingAnchor constant:20],
            [stack.trailingAnchor constraintEqualToAnchor:vc.view.safeAreaLayoutGuide.trailingAnchor constant:-20],
            [stack.centerYAnchor constraintEqualToAnchor:vc.view.centerYAnchor],
            [next.widthAnchor constraintEqualToAnchor:stack.widthAnchor],
            [picker.widthAnchor constraintEqualToConstant:64],
            [picker.heightAnchor constraintEqualToConstant:64]
        ]];
        self.window.rootViewController=vc;
        [self.window makeKeyAndVisible];
        return YES;
    }
#endif
    [self installTimelineForRun:run token:token fromPicker:NO];
    return YES;
}

- (void)installTimelineForRun:(NSString *)run token:(NSString *)token fromPicker:(BOOL)fromPicker {
    TimelineController *vc=[TimelineController new];
    NSString *error=nil;
    NSCharacterSet *hex=[NSCharacterSet characterSetWithCharactersInString:@"0123456789abcdefABCDEF"];
    BOOL valid=validRun(run) && token.length>=32 && token.length<=128 &&
        [token rangeOfCharacterFromSet:hex.invertedSet].location==NSNotFound;
    self.receiver=[[TimelineView alloc] initWithFrame:self.window.bounds];
    if (valid) self.receiver.log=[[TimelineLog alloc] initWithRun:run error:&error];
    else error=@"Supply a run ID and clock token at launch.";
    self.receiver.status=error ?: [NSString stringWithFormat:@"Touch Timeline  %@",run];
    if (self.receiver.log) {
        TimelineLog *log=self.receiver.log;
        NSMutableDictionary *start=[@{@"kind":@"started",@"schema":@1,
            @"uptime_s":@(NSProcessInfo.processInfo.systemUptime)} mutableCopy];
        if (fromPicker) {
            start[@"start_method"]=@"live-picker";
            start[@"process_id"]=@(NSProcessInfo.processInfo.processIdentifier);
        }
        [log row:start];
        self.clock=[[TimelineClock alloc] initWithRun:run token:token state:^(NSString *state,int code) {
            [log row:@{@"kind":@"clock_state",@"state":state,@"errno":@(code),
                       @"uptime_s":@(NSProcessInfo.processInfo.systemUptime)}];
        }];
    }
    vc.view=self.receiver; self.window.rootViewController=vc; [self.window makeKeyAndVisible];
#if TIMELINE_PIP_CLOCK
    if (self.receiver.log && [NSProcessInfo.processInfo.arguments containsObject:@"--timeline-pip-clock"]) {
        TimelineLog *log=self.receiver.log;
        self.pipClock=[[PipClock alloc] initWithParent:vc log:^(NSDictionary *row){ [log row:row]; }];
        [self.pipClock start];
    }
#endif
}

#if TIMELINE_BROADCAST_PICKER
- (void)configurePickerForLaunch:(NSDictionary *)options {
    self.presentsBroadcastPicker=YES;
    NSString *nonce=arg(@"--picker-nonce");
    if (!options[UIApplicationLaunchOptionsURLKey] && !arg(@"--timeline-token") && privateHex(nonce) &&
        [NSProcessInfo.processInfo.arguments containsObject:@"--timeline-metal"]) self.pickerNonce=nonce;
}

- (BOOL)application:(UIApplication *)app openURL:(NSURL *)url options:(NSDictionary *)options {
    if (!self.presentsBroadcastPicker) return NO;
    NSDictionary *request=markerRequest(url,self.pickerNonce);
    if (!request) return NO;
    self.pickerNonce=nil; // The live process can start at most one timeline.
    self.pendingRun=request[@"run"];
    self.pendingToken=request[@"token"];
    if (app.applicationState==UIApplicationStateActive) [self configureForeground:app];
    return YES;
}
#endif

- (void)applicationDidEnterBackground:(UIApplication *)app {
#if TIMELINE_PIP_CLOCK
    // Keep the clock visible when the helper returns for the closing marker.
    // Export switches back to the game only after both marker periods finish.
    if (self.pipWasBackgrounded) [self.pipClock stop];
    if (self.pipClock) self.pipWasBackgrounded=YES;
#endif
    if (self.presentsBroadcastPicker) app.idleTimerDisabled=NO;
}
- (void)applicationDidBecomeActive:(UIApplication *)app {
    [self configureForeground:app];
}

- (void)configureForeground:(UIApplication *)app {
#if TIMELINE_BROADCAST_PICKER
    if (self.pendingRun) {
        NSString *run=self.pendingRun, *token=self.pendingToken;
        self.pendingRun=nil; self.pendingToken=nil;
        self.presentsBroadcastPicker=NO;
        [self installTimelineForRun:run token:token fromPicker:YES];
    }
#endif
    if (self.presentsBroadcastPicker) {
        // The iOS consent sheet can make the app inactive while it remains visible.
        app.idleTimerDisabled=YES;
        return;
    }
    if (!self.receiver.log || self.timelineActive) return;
    self.timelineActive=YES;
    [self.receiver becomeFirstResponder];
    [self.receiver.log row:@{@"kind":@"active",@"uptime_s":@(NSProcessInfo.processInfo.systemUptime)}];
    app.idleTimerDisabled=YES;
    self.receiver.link=[CADisplayLink displayLinkWithTarget:self.receiver selector:@selector(tick:)];
    [self.receiver.link addToRunLoop:NSRunLoop.mainRunLoop forMode:NSRunLoopCommonModes];
    [self.clock setForeground:YES];
}
- (void)applicationWillResignActive:(UIApplication *)app {
    if (!self.timelineActive) return;
    self.timelineActive=NO;
    [self.clock setForeground:NO];
    [self.receiver.link invalidate]; self.receiver.link=nil;
    [self.receiver.log row:@{@"kind":@"inactive",@"uptime_s":@(NSProcessInfo.processInfo.systemUptime)}];
}
@end
int main(int argc,char **argv) {
    @autoreleasepool { return UIApplicationMain(argc,argv,nil,NSStringFromClass(App.class)); }
}
