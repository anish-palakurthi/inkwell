# inkwell

Handwriting input for an inertial stylus. The pen streams motion from a 6-axis
IMU and a tip force sensor over Bluetooth Low Energy; inkwell reconstructs what
was written and types it into whichever application has focus.

It is a driver, not an app. There is no window and no canvas — the output is
keystrokes.
