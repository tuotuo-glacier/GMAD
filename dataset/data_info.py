import numpy as np

# 定义允许的数据集名称

# corresponding data type: {"CAVE": ".tiff", "CAVE_dip": ".tiff","NTIRE": ".mat", 
# "Unispectral": ".tif", "Unispectral_dip": ".tiff","Stereo_dip": ".tiff", "Stereo": ".tif", "ICVL": ""}
def get_data_min_max(dataset_name):

    dataset_min_max = {
        "ICVL": {
            "min": [0.] * 25,
            "max": [196., 237., 126., 136., 222., 213., 255., 255., 242., 189., 
                    255., 205., 231., 180., 173., 174., 221., 150., 178., 182., 
                    168., 189., 172., 170., 145.]
        },
        "NTIRE": {
            "min": [3.7185e-04, 4.0765e-04, 3.1866e-04, 3.3001e-04, 3.8545e-04, 4.1102e-04,
                       3.9799e-04, 5.0874e-04, 1.1398e-04, 3.1853e-04, 3.2543e-04, 3.3516e-04,
                       9.9903e-05, 2.4848e-04, 3.0937e-04, 3.0826e-04],
            "max": [1.0000, 1.0000, 0.8521, 0.7048, 1.0000, 1.0000, 1.0000, 1.0000, 0.5395, 
                    1.0000, 0.9650, 1.0000, 0.5593, 0.9115, 0.9216, 0.9754]
        },
        "Stereo": {
            "min": [0.],
            "max": [255.]
        },
        "Stereo_dip": {
            "min": [0.]*16,
            "max": [254., 254., 254., 254., 255., 255., 255., 255., 255., 255., 255., 255., 254., 255., 255., 254.]
        },
        "CAVE": {
            "min": [0.]*16,
            "max": [255.]*16
        },
        "CAVE_dip": {
            "min": [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
            "max": [0.9988, 0.9994, 0.9971, 0.9962, 0.9987, 0.9987, 0.9988, 0.9988, 0.9974, 0.9974, 0.9978, 0.9981, 0.9990, 0.9991, 0.9992, 0.9993]
        },
        "Mosaic25": {
            "min": [0.],
            "max": [255.]
        },
        "Mosaic25_dip": {
            "min": [0.]*25,
            "max": [0.9997, 1.0000, 1.0000, 1.0000, 0.9995, 1.0000, 1.0000, 1.0000, 1.0000,
                       0.9996, 1.0000, 1.0000, 1.0000, 1.0000, 0.9998, 0.9994, 0.9998, 0.9994,
                       0.9996, 0.9995, 1.0000, 1.0000, 1.0000, 1.0000, 0.9987]
        }
    }

    if dataset_name in dataset_min_max:
        min_values = dataset_min_max[dataset_name]["min"]
        max_values = dataset_min_max[dataset_name]["max"]
        return min_values, max_values

    raise ValueError(f"Min/Max values for dataset {dataset_name} are not defined.")


def getWaveLen(dataset_name):

    dataset_wl = {
        "ICVL": {
            "wl": []
        },
        "NTIRE": {
            "wl": []
        },
        "Stereo": {
            "wl": []
        },
        "CAVE": {
            "wl": []
        },
        "Unispectral": {
            "wl": []
        }
    }

    if dataset_name in dataset_wl:
        wl_values = dataset_wl[dataset_name]["mean"]
        return wl_values

    raise ValueError(f"wl values for dataset {dataset_name} are not defined.")

def selectBand2RGB(cube, dataset_name):
    """ cube format: HWC """

    # normalization

    max_value = np.max(cube)
    if max_value <= 1.0:
        cube = cube*255

    if dataset_name in ["CAVE", "CAVE_dip"]:
        img = np.concatenate( (cube[:, :, 10:11], cube[:, :, 6:7], cube[:, :, 0:1]), axis=2).astype(np.uint8)   
    if dataset_name in ["Mosaic25_dip", "NTIRE", "ICVL", "Mosaic25"]:
        img = np.concatenate( (cube[:, :, 5:6], cube[:, :, 10:11], cube[:, :, 15:16]), axis=2).astype(np.uint8) 
    if dataset_name in ["Stereo", "Stereo_dip"]:
        img = np.concatenate( (cube[:, :, 0:1], cube[:, :, 14:15], cube[:, :, 3:4]) , axis=2).astype(np.uint8)

    return img
    

def inverse_linear_norm(data, dataset_name):
    """
    将线性归一化的数据还原到原始分布。

    Args:
        data (numpy.ndarray): 线性归一化的数据，形状为CHW。
        dataset_name (str): 数据集名称，用于获取对应的最小值和最大值。

    Returns:
        numpy.ndarray: 还原后的数据，形状与输入相同chw。
    """

    # CHW to HWC
    data = data.transpose(1, 2, 0) 
        
    data_min, data_max = get_data_min_max(dataset_name)

    num_dims = data.ndim
    # 将 mean 和 std 转换为 合适形状 以便广播
    if num_dims == 3:  # 三维数据 whc 或 hwc
        data_min = np.array(data_min, dtype=data.dtype).reshape(1, 1, -1)
        data_max = np.array(data_max, dtype=data.dtype).reshape(1, 1, -1)
    elif num_dims == 2:  # 二维数据 hc 或 wc
        data_min = np.array(data_min, dtype=data.dtype).reshape(1, -1)
        data_max = np.array(data_max, dtype=data.dtype).reshape(1, -1)
    else:
        raise ValueError("Unsupported data dimensionality. Expected 2D or 3D array.")

    # 数据反归一化
    original_data = data * (data_max - data_min) + data_min
    print("inverse_linear_norm")
    
    # hwc to chw
    original_data = original_data.transpose(2, 0, 1) 
    return original_data