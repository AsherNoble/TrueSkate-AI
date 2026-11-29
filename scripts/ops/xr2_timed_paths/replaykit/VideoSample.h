#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>

NSArray<NSDictionary *> *XR2TimingAttachments(CMSampleBufferRef sample);

NSDictionary *XR2VideoSample(CMSampleBufferRef sample, NSNumber *orientation, double callbackUptime);
NSDictionary *XR2DelayedRead(CMSampleBufferRef sample, NSNumber *orientation, double callbackUptime,
                             double earlyBegin, double earlyEnd, NSUInteger delayMs, double broadcastEnd);
NSData *XR2PacketData(NSDictionary *data, NSString *key, NSString *stream, NSUInteger sequence);
