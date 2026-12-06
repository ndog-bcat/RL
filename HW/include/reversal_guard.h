#pragma once
#include <stdint.h>

// Both bridge inputs must stay LOW for this long before an opposite drive.
constexpr uint32_t REVERSE_COAST_MS = 200;

class ReversalGuard {
public:
    void request(int pwm, int dir, uint32_t now) {
        targetPwm = pwm;
        targetDirection = dir;
        if (pwm == 0 || (outputPwm > 0 && dir != lastDriveDirection)) {
            stop(now);
        }
        update(now);
    }

    void update(uint32_t now) {
        if (targetPwm == 0) return;
        if (outputPwm == 0 && lastDriveDirection != 0 &&
            targetDirection != lastDriveDirection &&
            uint32_t(now - stoppedAt) < REVERSE_COAST_MS) return;
        outputPwm = targetPwm;
        outputDirection = targetDirection;
        lastDriveDirection = targetDirection;
    }

    int pwm() const { return outputPwm; }
    int direction() const { return outputDirection; }
    bool pending() const { return targetPwm > 0 && outputPwm == 0; }

private:
    void stop(uint32_t now) {
        // Repeated STOPs must not restart the elapsed coast time.
        if (outputPwm > 0) stoppedAt = now;
        outputPwm = 0;
    }
    int targetPwm = 0;
    int targetDirection = 1;
    int outputPwm = 0;
    int outputDirection = 1;
    int lastDriveDirection = 0;
    uint32_t stoppedAt = 0;
};
