#include <cassert>
#include "reversal_guard.h"

int main() {
    ReversalGuard guard;
    guard.request(255, 1, 100);
    assert(guard.pwm() == 255 && !guard.pending());
    guard.request(255, -1, 110);
    assert(guard.pwm() == 0 && guard.pending());
    guard.update(309);
    assert(guard.pwm() == 0);
    guard.update(310);
    assert(guard.pwm() == 255 && guard.direction() == -1);

    // Explicit STOP then opposite command must preserve the same minimum gap.
    guard.request(0, -1, 400);
    guard.request(0, -1, 420);
    guard.request(192, 1, 450);
    guard.update(599);
    assert(guard.pwm() == 0);
    guard.update(600);
    assert(guard.pwm() == 192 && guard.direction() == 1);

    // Keepalives and same-direction PWM changes must not interrupt output.
    guard.request(192, 1, 601);
    guard.request(255, 1, 602);
    assert(guard.pwm() == 255 && !guard.pending());

    // STOP cancels a pending reversal, including after its deadline passes.
    guard.request(255, -1, 700);
    guard.request(0, -1, 710);
    guard.update(1000);
    assert(guard.pwm() == 0 && !guard.pending());
    guard.request(255, -1, 1001);
    assert(guard.pwm() == 255); // The earlier STOP already lasted >= 200ms.

    // Millisecond counter rollover must not bypass the gap.
    ReversalGuard rollover;
    rollover.request(255, 1, UINT32_MAX - 100);
    rollover.request(255, -1, UINT32_MAX - 50);
    rollover.update(148);
    assert(rollover.pwm() == 0);
    rollover.update(149);
    assert(rollover.pwm() == 255 && rollover.direction() == -1);
}
