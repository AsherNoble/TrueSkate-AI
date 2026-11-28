#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>

NSDictionary *XR2VideoSample(CMSampleBufferRef sample, NSNumber *orientation, double callbackUptime);
NSData *XR2PacketData(NSDictionary *data, NSString *key, NSString *stream, NSUInteger sequence);
