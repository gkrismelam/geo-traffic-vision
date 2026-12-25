import numpy as np

class Kalman1D:

    def __init__(self, x0, v, P0 = 100.0, Q = 0.1, R = 9.0):
        self.x0 = x0
        self.v = v
        self.P0 = P0
        self.Q = Q
        self.R = R
        self.K = 0.0

    def predict(self):
        self.x0 = self.x0 + self.v
        self.P0 = self.P0 + self.Q

    def update(self, z):
        self.K = self.P0 / (self.P0 + self.R)
        self.x0 = self.x0 + self.K * (z - self.x0)
        self.P0 = (1 - self.K) * self.P0

if __name__ == "__main__":
    

    kf = Kalman1D(x0 = 0.0, v = 4.0, P0 = 100.0, Q = 0.1, R = 9.0)

    raw_errors = []
    kf_errors = []

    for frame in range(40):
        true_pos = 4 * frame
        measured_pos = true_pos + np.random.normal(0, 3)

        if frame > 0:
            kf.predict()

        if not (20 <= frame <= 25):
            kf.update(measured_pos)

        raw_errors.append(abs(measured_pos - true_pos))
        kf_errors.append(abs(kf.x0 - true_pos))

        print(f"frame {frame:2d}  true {true_pos:6.1f}  measured {measured_pos:6.1f}  "f"filter {kf.x0:6.1f}  K {kf.K:.3f}  "f"P {kf.P0:.2f}")

    print(f"avg raw error:    {np.mean(raw_errors):.2f}")
    print(f"avg filter error: {np.mean(kf_errors):.2f}")
        