"""
clock_model.py

Implements the onboard satellite clock model from the base paper:
    x(t_{k+1}) = F x(t_k) + B_tau * m + K_k

State vector x = [bias, drift]
  - bias  (x1): time deviation of the clock, in nanoseconds
  - drift (x2): frequency deviation of the clock, in ns/s

F, B_tau, m are the deterministic clock dynamics.
Q is the process noise covariance, driven by two diffusion coefficients:
  - sigma1 : White Frequency Modulation (WFM) noise intensity
  - sigma2 : Random Walk Frequency Modulation (RWFM) noise intensity

These sigma values are normally derived from the clock's Allan deviation.
The defaults below are the same order of magnitude used in the base paper.
"""

import numpy as np


class ClockModel:
    def __init__(self, tau=1.0, sigma1=2e-13, sigma2=1e-12, mu1=0.0, mu2=0.0):
        """
        tau    : sampling interval in seconds (time between measurement epochs)
        sigma1 : WFM diffusion coefficient
        sigma2 : RWFM diffusion coefficient
        mu1    : systematic time offset / constant bias term (usually 0, EKF estimates this)
        mu2    : systematic frequency drift / linear trend term (usually 0)
        """
        self.tau = tau
        self.sigma1 = sigma1
        self.sigma2 = sigma2
        self.mu1 = mu1
        self.mu2 = mu2

    def F(self):
        """State transition matrix (Eq. 3 in the paper)."""
        tau = self.tau
        return np.array([[1.0, tau],
                          [0.0, 1.0]])

    def B_tau(self):
        """Control input matrix for systematic fluctuations m."""
        tau = self.tau
        return np.array([[tau, tau**2 / 2.0],
                          [0.0, tau]])

    def m(self):
        """Systematic fluctuation vector [mu1, mu2]."""
        return np.array([self.mu1, self.mu2])

    def Q(self):
        """
        Process noise covariance matrix (Eq. 2 in the paper).
        Captures random oscillator fluctuations (WFM + RWFM).
        """
        tau = self.tau
        s1, s2 = self.sigma1, self.sigma2
        q11 = s1 * tau + s2 * (tau**3) / 3.0
        q12 = s2 * (tau**2) / 2.0
        q22 = s2 * tau
        return np.array([[q11, q12],
                          [q12, q22]])

    def predict(self, x, P):
        """
        One prediction step of the clock model:
            x_pred = F x + B_tau * m
            P_pred = F P F^T + Q
        """
        F = self.F()
        x_pred = F @ x + self.B_tau() @ self.m()
        P_pred = F @ P @ F.T + self.Q()
        return x_pred, P_pred
