from matplotlib import pyplot as plt
import numpy as np
import math
from PIL import Image
from scipy import integrate
import TurbSim_v1_main as util

def SimTiltBlur(Path,type,param_obj):
    if (type == 0):
        # Cn2 = random.uniform(1e-17, 1e-16)
        Cn2 = 2e-16;
    elif (type == 1):
        Cn2 = 5e-16;
    else:
        Cn2 = 5e-15;

    def f1(z):
        return (z / param_obj['L']) ** (5 / 3);

    integ, _ = integrate.quad(f1, 0, param_obj['L']);

    r0 = ((0.423 * (2 * np.pi / param_obj['wvl']) ** 2) * Cn2 * integ) ** (-3 / 5);  # 大气相干长度(也称：Fried参数). D/r0的大小相当重要

    param_obj['Cn2'] = Cn2  # 大气折射率结构参数
    param_obj['r0'] = r0  # 相干长度
    param_obj['Dr0'] = param_obj['D'] / r0  # 孔径与相干长度之比

    # 对图像进行截取
    img_in = Image.open(Path);
    img_in = img_in.resize((param_obj['N'], param_obj['N']));

    I = np.asfarray(img_in);

    # 先倾斜再模糊
    img_tilt, _ = util.genTiltImg(I, param_obj)
    img_blur = util.genBlurImage(param_obj, img_tilt)

    img_blur = Image.fromarray(np.uint8(img_blur));
    img_blur = img_blur.convert('RGB')

    return img_in,img_blur

if __name__ == '__main__':
    N = 512  # 图片的尺寸 -- 假设图片为方型 单位(像素)
    # 对图像进行截取
    Path='/media/aiofm/F/GOT-10KDataSet/full_data/val_data/val/GOT-10k_Val_000112/00000005.jpg'

    D = 0.305  # 光学系统的口径 单位(米)
    L = 7000  # 传播距离 单位(米)
    wvl = 0.525e-6  # 平均波长 单位(米)-- 通常，在光谱中间适当的位置就足够了
    obj_size = N * L * wvl / (2 * D);  # 目标平面的尺寸大小，单位(米)
    Cn2 = 5e-17;  # 大气结构参数Cn2 单位(m^(-2/3))

    def f1(z):
        return (z / L) ** (5 / 3);


    integ, _ = integrate.quad(f1, 0, L);
    r0 = ((0.423 * (2 * math.pi / wvl) ** 2) * Cn2 * integ) ** (-3 / 5);  # 大气相干长度(也称：Fried参数). D/r0的大小相当重要

    param_obj = util.p_obj(N, D, L, r0, wvl, obj_size)  # 生成参数对象时，会在此函数中计算其他一些内容，有关详细信息，请参阅def

    S = util.gen_PSD(param_obj)  # 生成功率谱密度 PSD
    param_obj['S'] = S  # 为方便起见，将PSD附加到参数对象
    type = 1

    Origin_img, T_B_img = SimTiltBlur(Path, type, param_obj)

    Origin_img.show()
    T_B_img.show()