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

static uint8_t orientedLuma(const uint8_t *base, size_t stride, size_t rawW, size_t rawH,
                            size_t u, size_t v, int orientation, OSType format) {
    size_t x = orientation>=5 ? v : u, y = orientation>=5 ? u : v;
    if (orientation==2 || orientation==3 || orientation==7 || orientation==8) x=rawW-1-x;
    if (orientation==3 || orientation==4 || orientation==6 || orientation==7) y=rawH-1-y;
    return luma(base,stride,x,y,format);
}

static NSData *fingerprint(CVPixelBufferRef image, int orientation) {
    OSType format = CVPixelBufferGetPixelFormatType(image);
    BOOL rgb = format == kCVPixelFormatType_32BGRA;
    if (!rgb && format != kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            && format != kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) return nil;
    if (orientation<1 || orientation>8) return nil;
    size_t rawW=CVPixelBufferGetWidth(image), rawH=CVPixelBufferGetHeight(image);
    size_t w=orientation>=5 ? rawH : rawW, h=orientation>=5 ? rawW : rawH;
    if (w < 100 || h < w || fabs((double)h/w - 896./414.) > .02) return nil;
    if (CVPixelBufferLockBaseAddress(image, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return nil;
    const uint8_t *base = rgb ? CVPixelBufferGetBaseAddress(image) : CVPixelBufferGetBaseAddressOfPlane(image,0);
    size_t stride = rgb ? CVPixelBufferGetBytesPerRow(image) : CVPixelBufferGetBytesPerRowOfPlane(image,0);
    uint8_t pixels[18+32*20];
    for (int i=0; i<18; i++)
        pixels[i]=orientedLuma(base,stride,rawW,rawH,(size_t)((1.5+i)*w/20.),
                               (size_t)(.12*h+.0375*w),orientation,format);
    for (int row=0; row<32; row++) for (int col=0; col<20; col++) {
        int sum=0;
        for (int j=0; j<4; j++) for (int i=0; i<4; i++) {
            size_t x=(size_t)(w*(.08+.84*(col+(i+.5)/4)/20));
            size_t y=(size_t)(h*(.18+.70*(row+(j+.5)/4)/32));
            sum+=orientedLuma(base,stride,rawW,rawH,x,y,orientation,format);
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
    double _lastAnnouncement;
    NSData *_startPacket;
    BOOL _finished;
    dispatch_source_t _limit;
}

- (void)emit:(NSDictionary *)data {
    NSMutableDictionary *message = [data mutableCopy];
    message[@"key"]=_config[@"key"];
    message[@"stream"]=_stream;
    message[@"sequence"]=@(_seq++);
    NSData *packet=[NSJSONSerialization dataWithJSONObject:message options:0 error:nil];
    if ([data[@"kind"] isEqual:@"start"]) _startPacket=packet;
    if (packet.length && packet.length < 1472) {
        send(_socket,packet.bytes,packet.length,MSG_DONTWAIT);
        if ([data[@"kind"] isEqual:@"end"]) send(_socket,packet.bytes,packet.length,MSG_DONTWAIT);
    }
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
        // iOS Local Network consent may delay the first packet. Reuse exactly the
        // same sequence-zero announcement so the receiver can recognize this run.
        if (received-_lastAnnouncement>=1 && _startPacket.length) {
            send(_socket,_startPacket.bytes,_startPacket.length,MSG_DONTWAIT);
            _lastAnnouncement=received;
        }
        CMTime pts=CMSampleBufferGetPresentationTimeStamp(sample);
        CVPixelBufferRef buffer=CMSampleBufferGetImageBuffer(sample);
        NSNumber *rotation=(__bridge NSNumber *)CMGetAttachment(sample,(__bridge CFStringRef)RPVideoSampleOrientationKey,NULL);
        NSData *pixels=buffer ? fingerprint(buffer,rotation ? rotation.intValue : 1) : nil;
        if (!pixels || !CMTIME_IS_NUMERIC(pts) || pts.timescale<=0) {
            [self emit:@{@"kind":@"unsupported", @"orientation":rotation ?: @0,
                         @"format":@(buffer ? CVPixelBufferGetPixelFormatType(buffer) : 0)}];
            return;
        }
        [self emit:@{@"kind":@"video", @"pts":@(pts.value), @"scale":@(pts.timescale),
                     @"epoch":@(pts.epoch), @"flags":@(pts.flags), @"callback_uptime_s":@(received),
                     @"orientation":rotation ?: @1, @"format":@(CVPixelBufferGetPixelFormatType(buffer)),
                     @"cells":[pixels base64EncodedStringWithOptions:0]}];
    }
}
@end
