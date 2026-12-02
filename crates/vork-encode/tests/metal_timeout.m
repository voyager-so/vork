// CPU-only: run the encoder's real handoff and completion block on a fake Metal queue.
#import "../native/encode.m"
#include <assert.h>

typedef struct { atomic_bool lost; int64_t code; } TestLoss;
bool vork_encoder_lost(void *p) { return atomic_load(&((TestLoss *)p)->lost); }
void vork_encoder_metal_error(void *p, int64_t code) {
    assert(code==MTLCommandBufferErrorTimeout);
    ((TestLoss *)p)->code=code;
    atomic_store(&((TestLoss *)p)->lost,true);
}
void vork_encoder_release_loss(void *p) { free(p); }

@interface TestCommand : NSObject
@property(copy) MTLCommandBufferHandler completion;
@end
@implementation TestCommand
- (void)addCompletedHandler:(MTLCommandBufferHandler)handler { self.completion=handler; }
- (void)commit { self.completion((id<MTLCommandBuffer>)self); }
- (MTLCommandBufferStatus)status { return MTLCommandBufferStatusError; }
- (NSError *)error {
    return [NSError errorWithDomain:MTLCommandBufferErrorDomain code:MTLCommandBufferErrorTimeout userInfo:nil];
}
@end

@interface TestQueue : NSObject
@property NSUInteger submitted;
@end
@implementation TestQueue
- (id<MTLCommandBuffer>)commandBuffer {
    self.submitted++;
    return (id<MTLCommandBuffer>)[TestCommand new];
}
@end

int main(void) {
    @autoreleasepool {
        alarm(5); // A regression must not hang a CPU test.
        TestLoss *loss=calloc(1,sizeof(*loss));
        Encoder *encoder=calloc(1,sizeof(*encoder));
        enc_monitor(encoder,loss);
        encoder->pending=dispatch_group_create();
        encoder->handoff=dispatch_queue_create("timeout-test",DISPATCH_QUEUE_SERIAL);
        encoder->ready=(void *)CFBridgingRetain([NSMutableDictionary new]);
        NSObject *texture=[NSObject new];
        void *raw=(__bridge void *)texture;
        Surface surface={0};
        surface.consumed=dispatch_group_create();
        encoder->surfaces=(void *)CFBridgingRetain(@{[NSValue valueWithPointer:raw]:
            [NSValue valueWithPointer:&surface]});
        TestQueue *queue=[TestQueue new];
        assert(enc_push(encoder,raw,raw,(__bridge void *)queue,0)!=0);
        assert(loss->code==MTLCommandBufferErrorTimeout && enc_metal_error(encoder)==loss->code);
        assert(enc_push(encoder,raw,raw,(__bridge void *)queue,1)!=0 && queue.submitted==1);
        // Hold a second handoff open indefinitely. Shutdown must return after loss.
        dispatch_group_enter(encoder->pending);
        enc_drop(encoder);
        dispatch_group_leave(encoder->pending);
        dispatch_group_wait(encoder->pending,DISPATCH_TIME_FOREVER);
        // Terminal shutdown deliberately retained these callback owners for process exit.
    }
    return 0;
}
