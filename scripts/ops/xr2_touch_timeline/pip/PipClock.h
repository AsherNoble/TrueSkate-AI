#import <UIKit/UIKit.h>

@interface PipClock : NSObject
- (instancetype)initWithParent:(UIViewController *)parent log:(void (^)(NSDictionary *))log;
- (void)start;
- (void)stop;
@end
