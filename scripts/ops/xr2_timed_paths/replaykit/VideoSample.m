#import "VideoSample.h"
#import <CoreVideo/CoreVideo.h>
#import <IOSurface/IOSurfaceRef.h>
#import <mach/mach_time.h>
#import <math.h>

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
    if (!base) {
        CVPixelBufferUnlockBaseAddress(image, kCVPixelBufferLock_ReadOnly);
        return nil;
    }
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

static NSArray<NSNumber *> *timeFields(CMTime time) {
    return @[@(time.value), @(time.timescale), @(time.flags), @(time.epoch)];
}

NSDictionary *XR2VideoSample(CMSampleBufferRef sample, NSNumber *orientation, double callbackUptime) {
    CMTime pts=CMSampleBufferGetPresentationTimeStamp(sample);
    CVPixelBufferRef buffer=CMSampleBufferGetImageBuffer(sample);
    IOSurfaceRef surface=buffer ? CVPixelBufferGetIOSurface(buffer) : NULL;
    uint32_t before=surface ? IOSurfaceGetSeed(surface) : 0;
    NSData *pixels=buffer ? fingerprint(buffer,orientation ? orientation.intValue : 1) : nil;
    uint32_t after=surface ? IOSurfaceGetSeed(surface) : 0;
    BOOL supported=pixels && CMTIME_IS_NUMERIC(pts) && pts.timescale>0;
    NSMutableDictionary *fields=[@{
        @"kind":supported ? @"video" : @"unsupported",
        @"pts":@(pts.value), @"scale":@(pts.timescale), @"flags":@(pts.flags), @"epoch":@(pts.epoch),
        @"callback_uptime_s":@(callbackUptime), @"orientation":orientation ?: @(supported ? 1 : 0),
        @"output_pts":timeFields(CMSampleBufferGetOutputPresentationTimeStamp(sample)),
        @"duration":timeFields(CMSampleBufferGetDuration(sample)),
        @"format":@(buffer ? CVPixelBufferGetPixelFormatType(buffer) : 0),
        @"size":buffer ? @[@(CVPixelBufferGetWidth(buffer)), @(CVPixelBufferGetHeight(buffer))] : NSNull.null,
        @"surface":surface ? @[@(IOSurfaceGetID(surface)), @(before), @(after)] : NSNull.null
    } mutableCopy];
    if (supported) fields[@"cells"]=[pixels base64EncodedStringWithOptions:0];
    return fields;
}

NSData *XR2PacketData(NSDictionary *data, NSString *key, NSString *stream, NSUInteger sequence) {
    NSMutableDictionary *fields=[data mutableCopy];
    fields[@"key"]=key;
    fields[@"stream"]=stream;
    fields[@"sequence"]=@(sequence);
    // An all-white fingerprint produces hundreds of "/" characters in Base64.
    // Escaping each one can push an otherwise valid frame over the UDP cap.
    return [NSJSONSerialization dataWithJSONObject:fields options:NSJSONWritingWithoutEscapingSlashes error:nil];
}

NSDictionary *XR2DelayedRead(CMSampleBufferRef sample, NSNumber *orientation, double callbackUptime,
                             double earlyBegin, double earlyEnd, NSUInteger delayMs, double broadcastEnd) {
    // The caller remains inside processSampleBuffer:withType: throughout. Never
    // retain the buffer for later, hold a pixel lock while sleeping, or busy-wait.
    double target=callbackUptime+delayMs/1000.;
    double cutoff=MIN(callbackUptime+.012,broadcastEnd);
    double now=NSProcessInfo.processInfo.systemUptime;
    if (delayMs>=1 && delayMs<=10 && target<cutoff && now<target) {
        // A relative Foundation sleep overshot by about 2 ms on the actual XR2.
        // Wait against an absolute Mach deadline, then measure the real wake time below.
        mach_timebase_info_data_t timebase;
        if (mach_timebase_info(&timebase) == KERN_SUCCESS && timebase.numer && timebase.denom) {
            double ticks=(target-now)*1e9*(double)timebase.denom/(double)timebase.numer;
            mach_wait_until(mach_absolute_time()+(uint64_t)ceil(ticks));
        }
    }
    double begin=NSProcessInfo.processInfo.systemUptime;
    NSDictionary *late=nil;
    NSString *status=@"missed";
    if (delayMs>=1 && delayMs<=10 && target<cutoff && begin>=target && begin<=cutoff)
        late=XR2VideoSample(sample,orientation,callbackUptime);
    double end=NSProcessInfo.processInfo.systemUptime;
    if (late) status=end>cutoff ? @"overran" : (late[@"cells"] ? @"read" : @"unsupported");
    NSMutableDictionary *row=[@{@"kind":@"delayed_read", @"status":status,
        @"source_pts":timeFields(CMSampleBufferGetPresentationTimeStamp(sample)),
        @"read_uptimes_s":@[@(earlyBegin),@(earlyEnd),@(begin),@(end)]} mutableCopy];
    if (late) row[@"surface"]=late[@"surface"];
    if (late[@"cells"]) row[@"cells"]=late[@"cells"];
    return row;
}

