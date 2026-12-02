import numpy as np
import os
from PIL import Image
import matplotlib.image as mpimg
from multiprocessing import Pool, cpu_count

# Optimized RPCA function using efficient SVD from SciPy
from scipy.linalg import svd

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
    img = mpimg.imread(Path)
    img_float = img.astype(float) / 255.0  # Normalize image

    # Separate image channels
    R, G, B = img_float[:, :, 0], img_float[:, :, 1], img_float[:, :, 2]

    # Apply RPCA to each channel
    L_R, _ = robust_pca(R)
    L_G, _ = robust_pca(G)
    L_B, _ = robust_pca(B)

    # Merge low-rank image
    L_img = np.stack([L_R, L_G, L_B], axis=2)

    return L_img


def save_image(L_img, num, Root_Path):
    # Save low-rank image
    save_Path = os.path.join(Root_Path,f'train{num}.JPEG')
    L_img_uint8 = (np.clip(L_img, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(L_img_uint8).save(save_Path)
    return save_Path


def main():
    txt = '/media/aiofm/F/20240920OnlyTilt/15e-16/Input_25/train.txt'
    save_txt = '/media/aiofm/F/20241014RPCA/train.txt'
    Root_Path = '/media/aiofm/F/20241014RPCA/15e-16/'

    if os.path.exists(save_txt):  # If file exists, remove it
        os.remove(save_txt)

    # Read the image paths
    fh = open(txt, 'r')
    imgs = []
    for line in fh:  # 迭代该列表#按行循环txt文本中的内

        line = line.strip('\n')
        line = line.rstrip('\n')
        line = line.rstrip(' ')
        # 删除 本行string 字符串末尾的指定字符，这个方法的详细介绍自己查询python
        words = line.split()
        imgs.append(words[25])

    # Process images in parallel
    num_cores = cpu_count()
    pool = Pool(num_cores)

    num = 0
    with open(save_txt, 'a') as file:
        for Path in imgs:
            L_img = process_image(Path)
            save_Path = save_image(L_img, num, Root_Path)
            file.write(f"{Path} {save_Path}\n")
            num += 1
            print(num)

    pool.close()
    pool.join()

if __name__ == "__main__":
    main()