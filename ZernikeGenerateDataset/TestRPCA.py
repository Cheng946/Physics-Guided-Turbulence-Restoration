from scipy.linalg import svd
import numpy as np
from PIL import Image
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

def robust_pca(M, lambda_param=None, mu=None, tol=1e-3, max_iter=1000):
    m, n = M.shape

    if lambda_param is None:
        lambda_param = 0.55 / np.sqrt(max(m, n))

    L = np.zeros((m, n))  # Low-rank matrix
    S = np.zeros((m, n))  # Sparse matrix
    Y = np.zeros((m, n))  # Dual variable

    if mu is None:
        mu = 0.75 / np.linalg.norm(M)

    rho = 1.5
    norm_M = np.linalg.norm(M, 'fro')

    for _ in range(max_iter):
        # Update low-rank matrix L using faster svd from SciPy
        U, sigma, Vt = svd(M - S + (1 / mu) * Y, full_matrices=False)
        sigma_thresh = np.maximum(sigma - (1 / mu), 0)
        L = U @ np.diag(sigma_thresh) @ Vt

        # Update sparse matrix S
        S = np.maximum(M - L + (1 / mu) * Y - lambda_param / mu, 0) + \
            np.minimum(M - L + (1 / mu) * Y + lambda_param / mu, 0)

        # Update dual variable Y
        Z = M - L - S
        Y = Y + mu * Z

        err = np.linalg.norm(Z, 'fro') / norm_M
        if err < tol:
            break

    return L, S

def process_image(Path):
    img = Image.open(Path).convert('L')
    img=np.array(img)
    img_float = img.astype(float) / 255.0  # Normalize image

    # Apply RPCA to each channel
    L_R, _ = robust_pca(img_float)

    return L_R

if __name__ == "__main__":
    # Path="/home/aiofm/15e-16_50/OnlyTilt2.png"
    Path = "/media/aiofm/F/20240920OnlyTilt/15e-16/Input_25/Test/Test_T_12.JPEG"

    L_img = process_image(Path)
    L_img_uint8 = (np.clip(L_img, 0, 1) * 255).astype(np.uint8)
    img=Image.fromarray(L_img_uint8)

    plt.imshow(L_img,cmap='gray')

    # plt.imshow(img,cmap='gray')
    plt.show()

