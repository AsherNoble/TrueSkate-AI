#import "PipClock.h"
#import <AVFoundation/AVFoundation.h>
#import <AVKit/AVKit.h>
#import <MetalKit/MetalKit.h>

@interface PipClock () <MTKViewDelegate, AVPictureInPictureControllerDelegate>
@end

@implementation PipClock {
    __weak UIViewController *_parent;
    void (^_log)(NSDictionary *);
    UIView *_inlineSource;
    MTKView *_marker;
    AVPictureInPictureVideoCallViewController *_content;
    AVPictureInPictureController *_pip;
    id<MTLCommandQueue> _queue;
    NSUInteger _frame;
    BOOL _stopped;
    BOOL _audioActive;
}

- (instancetype)initWithParent:(UIViewController *)parent log:(void (^)(NSDictionary *))log {
    if ((self = [super init])) {
        _parent = parent;
        _log = [log copy];
    }
    return self;
}

- (void)event:(NSString *)event error:(NSError *)error {
    NSMutableDictionary *entry = [@{@"kind": @"pip_state", @"state": event,
                                     @"uptime_s": @(NSProcessInfo.processInfo.systemUptime)} mutableCopy];
    if (error) {
        entry[@"error_domain"] = error.domain;
        entry[@"error_code"] = @(error.code);
        entry[@"error_message"] = error.localizedDescription;
    }
    _log(entry);
}

- (void)start {
    if (![AVPictureInPictureController isPictureInPictureSupported]) {
        [self event:@"unsupported" error:nil];
        return;
    }
    NSError *error = nil;
    AVAudioSession *audio = AVAudioSession.sharedInstance;
    if (![audio setCategory:AVAudioSessionCategoryPlayback mode:AVAudioSessionModeDefault
                     options:AVAudioSessionCategoryOptionMixWithOthers error:&error] ||
        ![audio setActive:YES error:&error]) {
        [self event:@"audio_session_unavailable" error:error];
        return;
    }
    _audioActive = YES;
    _content = [AVPictureInPictureVideoCallViewController new];
    _content.preferredContentSize = CGSizeMake(320, 128);
    _marker = [[MTKView alloc] initWithFrame:_content.view.bounds device:MTLCreateSystemDefaultDevice()];
    _queue = [_marker.device newCommandQueue];
    if (!_queue) {
        [self event:@"metal_unavailable" error:nil];
        [self stop];
        return;
    }
    _marker.delegate = self;
    _marker.colorPixelFormat = MTLPixelFormatBGRA8Unorm;
    _marker.framebufferOnly = NO;
    _marker.preferredFramesPerSecond = 60;
    _marker.autoResizeDrawable = NO;
    _marker.drawableSize = CGSizeMake(160, 64);
    _marker.autoresizingMask = UIViewAutoresizingFlexibleWidth | UIViewAutoresizingFlexibleHeight;
    [_content.view addSubview:_marker];

    _inlineSource = [[UIView alloc] initWithFrame:CGRectMake(16, _parent.view.bounds.size.height-108, 160, 64)];
    _inlineSource.backgroundColor = UIColor.darkGrayColor;
    _inlineSource.userInteractionEnabled = NO;
    [_parent.view addSubview:_inlineSource];
    AVPictureInPictureControllerContentSource *source =
        [[AVPictureInPictureControllerContentSource alloc] initWithActiveVideoCallSourceView:_inlineSource
                                                                      contentViewController:_content];
    _pip = [[AVPictureInPictureController alloc] initWithContentSource:source];
    _pip.delegate = self;
    _pip.canStartPictureInPictureAutomaticallyFromInline = NO;
    [self event:@"configured" error:nil];
    [self startWhenPossible:30];
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(60*NSEC_PER_SEC)), dispatch_get_main_queue(), ^{
        [self stop];
    });
}

- (void)startWhenPossible:(NSUInteger)remaining {
    if (_stopped) return;
    if (_pip.pictureInPicturePossible) {
        [self event:@"start_requested" error:nil];
        [_pip startPictureInPicture];
    } else if (remaining) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(.1*NSEC_PER_SEC)), dispatch_get_main_queue(), ^{
            [self startWhenPossible:remaining-1];
        });
    } else {
        [self event:@"never_possible" error:nil];
        [self stop];
    }
}

- (void)stop {
    if (_stopped) return;
    _stopped = YES;
    [self event:@"stop_requested" error:nil];
    _marker.paused = YES;
    if (_pip.pictureInPictureActive) [_pip stopPictureInPicture];
    [_inlineSource removeFromSuperview];
    if (_audioActive) {
        [AVAudioSession.sharedInstance setActive:NO withOptions:AVAudioSessionSetActiveOptionNotifyOthersOnDeactivation error:NULL];
        _audioActive = NO;
    }
}

- (void)pictureInPictureControllerDidStartPictureInPicture:(AVPictureInPictureController *)controller {
    [self event:@"active" error:nil];
}
- (void)pictureInPictureController:(AVPictureInPictureController *)controller
failedToStartPictureInPictureWithError:(NSError *)error {
    [self event:@"failed" error:error];
    [self stop];
}
- (void)pictureInPictureControllerDidStopPictureInPicture:(AVPictureInPictureController *)controller {
    [self event:@"stopped" error:nil];
    [self stop];
}
- (void)mtkView:(MTKView *)view drawableSizeWillChange:(CGSize)size {}

- (void)drawInMTKView:(MTKView *)view {
    if (_stopped || _frame >= 5000) return;
    id<CAMetalDrawable> drawable = view.currentDrawable;
    if (!drawable || drawable.texture.width != 160 || drawable.texture.height != 64) return;
    NSUInteger frame = ++_frame;
    const NSUInteger stride = 768;
    id<MTLBuffer> buffer = [view.device newBufferWithLength:stride*64 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> command = [_queue commandBuffer];
    if (!buffer || !command) return;
    for (NSUInteger y=0; y<64; y++) {
        uint32_t *row = (uint32_t *)((uint8_t *)buffer.contents + y*stride);
        for (NSUInteger x=0; x<160; x++) {
            NSUInteger column = x/8;
            uint32_t color = 0xff101010;
            if (y>=16 && y<48) {
                if (column==1) color = 0xffff00ff;
                else if (column==18) color = 0xff00ffff;
                else if (column>=2 && column<=17) {
                    BOOL bit = ((frame>>(column-2))&1) != 0;
                    if (y>=32) bit = !bit;
                    color = bit ? 0xfff8f8f8 : 0xff080808;
                }
            }
            row[x] = color;
        }
    }
    id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
    [blit copyFromBuffer:buffer sourceOffset:0 sourceBytesPerRow:stride sourceBytesPerImage:stride*64
              sourceSize:MTLSizeMake(160,64,1) toTexture:drawable.texture destinationSlice:0
        destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
    [blit endEncoding];
    void (^writeRow)(NSDictionary *) = _log;
    [drawable addPresentedHandler:^(id<MTLDrawable> shown) {
        writeRow(@{@"kind":@"pip_presented", @"frame_id":@(frame), @"presented_uptime_s":@(shown.presentedTime)});
    }];
    [command presentDrawable:drawable];
    [command commit];
}
@end
