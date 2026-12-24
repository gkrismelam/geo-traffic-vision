import numpy as np

class KalmanCV:

    def __init__(self, z0, R=9.0, q=0.1):
        self.x = np.array([z0, 0.0])
        self.P = np.diag([R, 100.0])
        self.F = np.array([[1.0, 1.0], [0.0, 1.0]])
        self.H = np.array([[1.0, 0.0]])
        self.Q = q * np.eye(2)
        self.R = np.array([[R]])
        self.K = np.zeros((2, 1))

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z):
        z = np.array([z])
        self.K = self.P @ self.H.T @ np.linalg.inv(self.H @ self.P @ self.H.T + self.R)
        self.x = self.x + self.K @ (z - self.H @ self.x)
        self.P = (np.eye(2) - self.K @ self.H) @ self.P

if __name__ == "__main__":

    def true_position(frame):
        if frame <= 20:
            return 4 * frame
        return 80 + 8 * (frame - 20)

    def run(q):
        first_measurement = 0.0 + np.random.normal(0, 3)
        kf = KalmanCV(z0=first_measurement, R=9.0, q = q)
        
        for frame in range(1, 40):
            true_pos = true_position(frame)
            measured_pos = true_pos + np.random.normal(0, 3)
            
            kf.predict()
            kf.update(measured_pos)
            
            if frame >= 18:
                print(f"q={q}  frame {frame:2d}  velocity {kf.x[1]:.2f}")

    for q in [0.01, 0.1, 1.0]:
        run(q)
        print()
        