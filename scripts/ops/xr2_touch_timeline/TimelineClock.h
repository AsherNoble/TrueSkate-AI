#import <Foundation/Foundation.h>

@interface TimelineClock : NSObject
- (instancetype)initWithRun:(NSString *)run token:(NSString *)token
                      state:(void (^)(NSString *state, int error))state;
- (void)setForeground:(BOOL)foreground;
@end
