#import <ReplayKit/ReplayKit.h>
#import <CoreVideo/CoreVideo.h>
#import <arpa/inet.h>
#import <sys/socket.h>
#import <unistd.h>

// The rig matches the 20x32 grayscale cells to original game frames. Preserve the
// marker-band cells separately; shrinking to the game grid would mix their bits.
static uint8_t luma(const uint8_t *base, size_t stride, size_t x, size_t y, OSType format) {
    if (format == kCVPixelFormatType_32BGRA) {
        const uint8_t *bgr = base + y*stride + x*4;
        return (77*bgr[2] + 150*bgr[1] + 29*bgr[0] + 128) >> 8;
    }
    int value = base[y*stride+x];
    if (format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)
        value = MIN(255, MAX(0, ((value-16)*255 + 109)/219));
    return value;
}

static NSData *fingerprint(CVPixelBufferRef image) {
    OSType format = CVPixelBufferGetPixelFormatType(image);
    BOOL rgb = format == kCVPixelFormatType_32BGRA;
    if (!rgb && format != kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            && format != kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) return nil;
    size_t w=CVPixelBufferGetWidth(image), h=CVPixelBufferGetHeight(image);
    if (w < 100 || h < w || fabs((double)h/w - 896./414.) > .02) return nil;
    if (CVPixelBufferLockBaseAddress(image, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return nil;
    const uint8_t *base = rgb ? CVPixelBufferGetBaseAddress(image) : CVPixelBufferGetBaseAddressOfPlane(image,0);
    size_t stride = rgb ? CVPixelBufferGetBytesPerRow(image) : CVPixelBufferGetBytesPerRowOfPlane(image,0);
    uint8_t pixels[18+32*20];
    for (int i=0; i<18; i++)
        pixels[i]=luma(base,stride,(size_t)((1.5+i)*w/20.),(size_t)(.12*h+.0375*w),format);
    for (int row=0; row<32; row++) for (int col=0; col<20; col++) {
        int sum=0;
        for (int j=0; j<4; j++) for (int i=0; i<4; i++) {
            size_t x=(size_t)(w*(.08+.84*(col+(i+.5)/4)/20));
            size_t y=(size_t)(h*(.18+.70*(row+(j+.5)/4)/32));
            sum+=luma(base,stride,x,y,format);
        }
        pixels[18+row*20+col]=(sum+8)/16;
    }
    CVPixelBufferUnlockBaseAddress(image, kCVPixelBufferLock_ReadOnly);
    return [NSData dataWithBytes:pixels length:sizeof(pixels)];
}

@interface SampleHandler : RPBroadcastSampleHandler
@end

@implementation SampleHandler {
    int _socket;
    NSDictionary *_config;
    NSString *_stream;
    NSUInteger _seq;
    double _started;
    BOOL _finished;
    dispatch_source_t _limit;
}

- (void)emit:(NSDictionary *)data {
    NSMutableDictionary *message = [data mutableCopy];
    message[@"key"]=_config[@"key"];
    message[@"stream"]=_stream;
    message[@"sequence"]=@(_seq++);
    NSData *packet=[NSJSONSerialization dataWithJSONObject:message options:0 error:nil];
    if (packet.length && packet.length < 1472)
        send(_socket,packet.bytes,packet.length,MSG_DONTWAIT);
}

- (void)finish:(NSString *)reason {
    @synchronized(self) {
        if (_finished) return;
        _finished=YES;
        if (_limit) dispatch_source_cancel(_limit);
        if (_socket>=0) {
            [self emit:@{@"kind":@"end", @"reason":reason}];
            close(_socket);
            _socket=-1;
        }
    }
}

- (void)broadcastStartedWithSetupInfo:(NSDictionary *)setupInfo {
    _socket=-1;
    NSURL *url=[NSBundle.mainBundle URLForResource:@"WitnessConfig" withExtension:@"plist"];
    _config=[NSDictionary dictionaryWithContentsOfURL:url];
    _stream=NSUUID.UUID.UUIDString;
    struct sockaddr_in peer={.sin_len=sizeof(peer),.sin_family=AF_INET,.sin_port=htons([_config[@"port"] intValue])};
    if ([_config[@"key"] length]==32 && inet_pton(AF_INET, [_config[@"receiver"] UTF8String], &peer.sin_addr)==1)
        _socket=socket(AF_INET,SOCK_DGRAM,0);
    if (_socket<0 || connect(_socket,(struct sockaddr *)&peer,sizeof(peer))!=0) {
        [self finishBroadcastWithError:[NSError errorWithDomain:@"XR2 ReplayKit" code:1
                              userInfo:@{NSLocalizedDescriptionKey:@"The local rig receiver is unavailable."}]];
        return;
    }
    _started=NSProcessInfo.processInfo.systemUptime;
    [self emit:@{@"kind":@"start", @"schema":@"xr2-replaykit-pts-v1", @"uptime":@(_started)}];
    _limit=dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER,0,0,dispatch_get_global_queue(QOS_CLASS_DEFAULT,0));
    dispatch_source_set_timer(_limit,dispatch_time(DISPATCH_TIME_NOW,60*NSEC_PER_SEC),DISPATCH_TIME_FOREVER,0);
    __weak SampleHandler *weakSelf=self;
    dispatch_source_set_event_handler(_limit,^{
        SampleHandler *handler=weakSelf;
        [handler finish:@"time limit"];
        [handler finishBroadcastWithError:[NSError errorWithDomain:@"XR2 ReplayKit" code:2
                    userInfo:@{NSLocalizedDescriptionKey:@"The one-minute diagnostic has ended."}]];
    });
    dispatch_resume(_limit);
}

- (void)broadcastPaused { @synchronized(self) { if (!_finished) [self emit:@{@"kind":@"pause"}]; } }
- (void)broadcastResumed { @synchronized(self) { if (!_finished) [self emit:@{@"kind":@"resume"}]; } }
- (void)broadcastFinished { [self finish:@"operator"]; }

- (void)processSampleBuffer:(CMSampleBufferRef)sample withType:(RPSampleBufferType)type {
    if (type!=RPSampleBufferTypeVideo) return;
    double received=NSProcessInfo.processInfo.systemUptime;
    @synchronized(self) {
        if (_finished || received-_started>=60 || _socket<0) return;
        CMTime pts=CMSampleBufferGetPresentationTimeStamp(sample);
        CVPixelBufferRef buffer=CMSampleBufferGetImageBuffer(sample);
        NSNumber *rotation=(__bridge NSNumber *)CMGetAttachment(sample,(__bridge CFStringRef)RPVideoSampleOrientationKey,NULL);
        NSData *pixels=buffer && (!rotation || rotation.intValue==1) ? fingerprint(buffer) : nil;
        if (!pixels || !CMTIME_IS_NUMERIC(pts) || pts.timescale<=0) {
            [self emit:@{@"kind":@"unsupported", @"orientation":rotation ?: @0,
                         @"format":@(buffer ? CVPixelBufferGetPixelFormatType(buffer) : 0)}];
            return;
        }
        [self emit:@{@"kind":@"video", @"pts":@(pts.value), @"scale":@(pts.timescale),
                     @"epoch":@(pts.epoch), @"flags":@(pts.flags), @"callback_uptime_s":@(received),
                     @"cells":[pixels base64EncodedStringWithOptions:0]}];
    }
}
@end
