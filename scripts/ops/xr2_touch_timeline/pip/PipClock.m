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
    UIButton *_startButton;
    MTKView *_marker;
    AVPictureInPictureVideoCallViewController *_content;
    AVPictureInPictureController *_pip;
    id<MTLCommandQueue> _queue;
    NSUInteger _frame;
    BOOL _stopped;
    BOOL _audioActive;
    BOOL _requested;
    NSUInteger _drawCalls, _missingDrawables, _wrongSize, _submitted;
    NSUInteger _lastDrawableWidth, _lastDrawableHeight;
#if TIMELINE_PIP_MEDIA
    AVPlayer *_player;
    AVPlayerLayer *_playerLayer;
    id _observer;
#endif
}

- (instancetype)initWithParent:(UIViewController *)parent log:(void (^)(NSDictionary *))log {
    if ((self = [super init])) {
        _parent = parent;
        _log = [log copy];
    }
    return self;
}

- (void)event:(NSString *)event error:(NSError *)error {
    UIApplicationState state=UIApplication.sharedApplication.applicationState;
    CGSize inlineSize=_inlineSource.bounds.size, markerSize=_marker.bounds.size;
    NSMutableDictionary *entry = [@{@"kind": @"pip_state", @"state": event,
        @"uptime_s": @(NSProcessInfo.processInfo.systemUptime),
        @"application_state":state==UIApplicationStateActive ? @"active" :
                             (state==UIApplicationStateInactive ? @"inactive" : @"background"),
        @"possible":@(_pip.pictureInPicturePossible), @"active":@(_pip.pictureInPictureActive),
        @"suspended":@(_pip.pictureInPictureSuspended), @"inline_window":@(_inlineSource.window!=nil),
        @"inline_key_window":@(_inlineSource.window.isKeyWindow),
        @"inline_points":@[@(inlineSize.width),@(inlineSize.height)], @"marker_window":@(_marker.window!=nil),
        @"marker_points":@[@(markerSize.width),@(markerSize.height)],
        @"draw_calls":@(_drawCalls), @"missing_drawables":@(_missingDrawables),
        @"wrong_drawable_size":@(_wrongSize), @"submitted_frames":@(_submitted),
        @"last_drawable_pixels":@[@(_lastDrawableWidth),@(_lastDrawableHeight)],
        @"button_enabled":@(_startButton.enabled)} mutableCopy];
    if (error) {
        entry[@"error_domain"] = error.domain;
        entry[@"error_code"] = @(error.code);
        entry[@"error_message"] = error.localizedDescription;
    }
#if TIMELINE_PIP_MEDIA
    entry[@"source"]=@"bounded-avplayer";
    entry[@"layer_ready"]=@(_playerLayer.readyForDisplay);
    entry[@"player_status"]=@(_player.timeControlStatus);
    entry[@"item_status"]=@(_player.currentItem.status);
#endif
    _log(entry);
}

#if TIMELINE_PIP_MEDIA
static NSArray *rawTime(CMTime time) {
    return @[@(time.value),@(time.timescale),@(time.flags),@(time.epoch)];
}

- (void)mediaAnchor {
    CMTimebaseRef item=_player.currentItem.timebase;
    if (!item) return;
    double before=NSProcessInfo.processInfo.systemUptime;
    CMClockRef host=CMClockGetHostTimeClock();
    CMTime now=CMClockGetTime(host), itemAnchor=kCMTimeInvalid, hostAnchor=kCMTimeInvalid;
    Float64 rate=0;
    OSStatus status=CMSyncGetRelativeRateAndAnchorTime(item,host,&rate,&itemAnchor,&hostAnchor);
    double after=NSProcessInfo.processInfo.systemUptime;
    _log(@{@"kind":@"pip_media_anchor",@"uptime_bracket_s":@[@(before),@(after)],@"host_now":rawTime(now),
           @"item_anchor":rawTime(itemAnchor),@"host_anchor":rawTime(hostAnchor),
           @"rate":isfinite(rate) ? @(rate) : NSNull.null,@"status":@(status),
           @"time_control":@(_player.timeControlStatus),@"item_status":@(_player.currentItem.status)});
}
#endif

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
    _inlineSource = [[UIView alloc] initWithFrame:CGRectMake(16, _parent.view.bounds.size.height-108, 160, 64)];
    _inlineSource.backgroundColor = UIColor.darkGrayColor;
    _inlineSource.userInteractionEnabled = NO;
    [_parent.view addSubview:_inlineSource];
#if TIMELINE_PIP_MEDIA
    NSURL *url=[NSBundle.mainBundle URLForResource:@"PipClockVideo" withExtension:@"mp4"];
    if (!url) { [self event:@"media_missing" error:nil]; [self stop]; return; }
    _player=[AVPlayer playerWithURL:url];
    _player.automaticallyWaitsToMinimizeStalling=NO;
    _player.actionAtItemEnd=AVPlayerActionAtItemEndPause;
    _playerLayer=[AVPlayerLayer playerLayerWithPlayer:_player];
    _playerLayer.frame=_inlineSource.bounds;
    _playerLayer.videoGravity=AVLayerVideoGravityResizeAspect;
    [_inlineSource.layer addSublayer:_playerLayer];
    _pip=[[AVPictureInPictureController alloc] initWithPlayerLayer:_playerLayer];
    _log(@{@"kind":@"pip_media_asset",@"sha256":[NSBundle.mainBundle objectForInfoDictionaryKey:@"PipMediaSHA256"] ?: @"",
           @"fps":@60,@"frames":@3600,@"first_code":@1});
    __weak PipClock *weakSelf=self;
    _observer=[_player addPeriodicTimeObserverForInterval:CMTimeMake(1,4) queue:dispatch_get_main_queue()
                                              usingBlock:^(CMTime t){ [weakSelf mediaAnchor]; }];
    [_player play];
#else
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
    _marker.translatesAutoresizingMaskIntoConstraints = NO;
    [_content.view addSubview:_marker];
    [NSLayoutConstraint activateConstraints:@[
        [_marker.leadingAnchor constraintEqualToAnchor:_content.view.leadingAnchor],
        [_marker.trailingAnchor constraintEqualToAnchor:_content.view.trailingAnchor],
        [_marker.topAnchor constraintEqualToAnchor:_content.view.topAnchor],
        [_marker.bottomAnchor constraintEqualToAnchor:_content.view.bottomAnchor]]];

    AVPictureInPictureControllerContentSource *source =
        [[AVPictureInPictureControllerContentSource alloc] initWithActiveVideoCallSourceView:_inlineSource
                                                                      contentViewController:_content];
    _pip = [[AVPictureInPictureController alloc] initWithContentSource:source];
#endif
    _pip.delegate = self;
    _pip.canStartPictureInPictureAutomaticallyFromInline = NO;
    UIButtonConfiguration *buttonStyle=UIButtonConfiguration.filledButtonConfiguration;
    buttonStyle.title=@"Start timing picture in picture";
    _startButton=[UIButton buttonWithConfiguration:buttonStyle primaryAction:nil];
    _startButton.isAccessibilityElement=YES;
    _startButton.accessibilityLabel=@"Start timing picture in picture";
    _startButton.accessibilityIdentifier=@"xr2.pip.start";
    _startButton.enabled=NO;
    _startButton.translatesAutoresizingMaskIntoConstraints=NO;
    [_startButton addTarget:self action:@selector(startFromButton:) forControlEvents:UIControlEventTouchUpInside];
    [_parent.view addSubview:_startButton];
    [NSLayoutConstraint activateConstraints:@[
        [_startButton.centerXAnchor constraintEqualToAnchor:_parent.view.centerXAnchor],
        [_startButton.bottomAnchor constraintEqualToAnchor:_parent.view.safeAreaLayoutGuide.bottomAnchor constant:-16.],
        [_startButton.heightAnchor constraintGreaterThanOrEqualToConstant:44.]]];
    [_parent.view layoutIfNeeded];
    [self event:@"configured" error:nil];
    [self checkButtonReadiness:60];
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(60*NSEC_PER_SEC)), dispatch_get_main_queue(), ^{
        [self stop];
    });
}

- (BOOL)readyToStart {
    return !_stopped && !_requested && UIApplication.sharedApplication.applicationState==UIApplicationStateActive
#if TIMELINE_PIP_MEDIA
        && _playerLayer.readyForDisplay && _player.rate>0
#endif
        && _inlineSource.window.isKeyWindow && _startButton.window==_inlineSource.window
        && _inlineSource.bounds.size.width>0 && _inlineSource.bounds.size.height>0
        && _startButton.bounds.size.width>0 && _startButton.bounds.size.height>0
        && _pip.pictureInPicturePossible && !_pip.pictureInPictureActive && !_pip.pictureInPictureSuspended;
}

- (void)checkButtonReadiness:(NSUInteger)remaining {
    if (_stopped || _requested) return;
    [_parent.view layoutIfNeeded];
    BOOL ready=[self readyToStart];
    if (_startButton.enabled!=ready) {
        _startButton.enabled=ready;
        [self event:ready ? @"button_ready" : @"button_unavailable" error:nil];
    }
    if (remaining) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(.15*NSEC_PER_SEC)),dispatch_get_main_queue(),^{
            [self checkButtonReadiness:remaining-1];
        });
    } else if (!ready) [self event:@"button_never_ready" error:nil];
}

- (void)startFromButton:(UIButton *)sender {
    [_parent.view layoutIfNeeded];
#if TIMELINE_PIP_MEDIA
    if (sender==_startButton && _requested && _pip.pictureInPictureActive &&
        UIApplication.sharedApplication.applicationState==UIApplicationStateActive && _startButton.window.isKeyWindow) {
        [self stop];
        return;
    }
#endif
    if (sender!=_startButton || !sender.enabled || ![self readyToStart]) {
        [self event:@"button_refused" error:nil];
        return;
    }
    _requested=YES;
    [self event:@"start_requested" error:nil];
    sender.enabled=NO;
    [_pip startPictureInPicture];
    // Bound diagnostics even when AVKit delivers no delegate callback at all.
    for (NSNumber *delay in @[@.25,@1,@3,@8]) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW,(int64_t)(delay.doubleValue*NSEC_PER_SEC)),
                       dispatch_get_main_queue(),^{ if (!self->_stopped) [self event:@"request_snapshot" error:nil]; });
    }
}

- (void)stop {
    if (_stopped) return;
    _stopped = YES;
    [self event:@"stop_requested" error:nil];
    _marker.paused = YES;
    if (_pip.pictureInPictureActive) [_pip stopPictureInPicture];
#if TIMELINE_PIP_MEDIA
    [self mediaAnchor];
    if (_observer) { [_player removeTimeObserver:_observer]; _observer=nil; }
    [_player pause];
#endif
    [_startButton removeFromSuperview];
    [_inlineSource removeFromSuperview];
    if (_audioActive) {
        [AVAudioSession.sharedInstance setActive:NO withOptions:AVAudioSessionSetActiveOptionNotifyOthersOnDeactivation error:NULL];
        _audioActive = NO;
    }
}

- (void)pictureInPictureControllerWillStartPictureInPicture:(AVPictureInPictureController *)controller {
    [self event:@"will_start" error:nil];
}
- (void)pictureInPictureControllerDidStartPictureInPicture:(AVPictureInPictureController *)controller {
    [self event:@"active" error:nil];
#if TIMELINE_PIP_MEDIA
    UIButtonConfiguration *style=UIButtonConfiguration.filledButtonConfiguration;
    style.title=@"Stop timing picture in picture";
    _startButton.configuration=style;
    _startButton.accessibilityLabel=style.title;
    _startButton.accessibilityIdentifier=@"xr2.pip.stop";
    _startButton.enabled=YES;
    [self mediaAnchor];
#endif
}
- (void)pictureInPictureControllerWillStopPictureInPicture:(AVPictureInPictureController *)controller {
    [self event:@"will_stop" error:nil];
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
    _drawCalls++;
    id<CAMetalDrawable> drawable = view.currentDrawable;
    if (!drawable) {
        if (++_missingDrawables==1) [self event:@"first_missing_drawable" error:nil];
        return;
    }
    _lastDrawableWidth=drawable.texture.width;
    _lastDrawableHeight=drawable.texture.height;
    if (drawable.texture.width != 160 || drawable.texture.height != 64) {
        if (++_wrongSize==1) [self event:@"unexpected_drawable_size" error:nil];
        return;
    }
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
    if (++_submitted==1) [self event:@"first_submitted_frame" error:nil];
}
@end
