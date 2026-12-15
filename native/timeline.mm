// Process-local Metal timestamps for the standalone diagnostic worker.
// No instrumentation is loaded by the inference and benchmark commands.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <atomic>
#include <mutex>
#include <vector>
#include <algorithm>

struct Sample { double submitted, start, end; };
static std::mutex guard;
static std::vector<Sample> samples;
static std::atomic<bool> active{false};
static dispatch_group_t pending;
static IMP original;
static SEL selector;

static void instrument(id<MTLCommandBuffer> buffer, SEL cmd) {
    if (active.load()) {
        dispatch_group_enter(pending);
        const double submitted = NSProcessInfo.processInfo.systemUptime;
        [buffer addCompletedHandler:^(id<MTLCommandBuffer> completed) {
            {
                std::lock_guard<std::mutex> lock(guard);
                samples.push_back({submitted, completed.GPUStartTime, completed.GPUEndTime});
            }
            dispatch_group_leave(pending);
        }];
    }
    reinterpret_cast<void (*)(id, SEL)>(original)(buffer, cmd);
}

extern "C" bool install_timeline() {
    @autoreleasepool {
        if (original) return true;
        id<MTLCommandQueue> queue = [MTLCreateSystemDefaultDevice() newCommandQueue];
        id<MTLCommandBuffer> buffer = [queue commandBufferWithUnretainedReferences];
        if (!buffer) return false;
        selector = @selector(commit);
        Class cls = object_getClass(buffer);
        Method method = class_getInstanceMethod(cls, selector);
        if (!method) return false;
        pending = dispatch_group_create();
        original = method_getImplementation(method);
        // Restrict the hook to this concrete class even if commit is inherited.
        class_replaceMethod(cls, selector, (IMP)instrument, method_getTypeEncoding(method));
        return true;
    }
}

extern "C" double start_timeline() {
    std::lock_guard<std::mutex> lock(guard);
    samples.clear();
    active.store(true);
    return NSProcessInfo.processInfo.systemUptime;
}

extern "C" int stop_timeline(Sample *out, int capacity) {
    active.store(false);
    if (dispatch_group_wait(pending, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC))) return -1;
    std::lock_guard<std::mutex> lock(guard);
    if (samples.size() > static_cast<size_t>(capacity)) return -2;
    std::copy(samples.begin(), samples.end(), out);
    return static_cast<int>(samples.size());
}
