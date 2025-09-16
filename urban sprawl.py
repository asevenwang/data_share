import pandas as pd
import numpy as np
import os

# 定义计算两点间距离的函数（Haversine公式）
def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371  # 地球半径，单位是千米
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    delta_phi = np.radians(lat2 - lat1)
    delta_lambda = np.radians(lon2 - lon1)
    a = np.sin(delta_phi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c

# 设定文件夹路径
folder_path = "E:\\data with paper\\CLCD"
files = os.listdir(folder_path)

# 遍历文件夹内的所有txt文件
for file_name in files:
    if file_name.startswith('CLCD') and file_name.endswith('.txt'):
        year = file_name[4:8]  # 从文件名提取年份
        file_path = os.path.join(folder_path, file_name)

        # 加载数据
        df = pd.read_csv(file_path, sep=",", encoding='utf-8', low_memory=False)
        print("初始数据前几行:")
        print(df.head())

        # 删除包含空值的关键字段行
        df = df.dropna(subset=['纬度', '经度', 'grid_code', 'code', 'lon', 'lat'])
        print("删除空值后的数据:")
        print(df.head())

        # 计算每个点到其城市中心点的距离
        df['distance'] = df.apply(
            lambda row: max(haversine_distance(row['纬度'], row['经度'], row['lat'], row['lon']), 1.000001), axis=1)
        print("计算距离后的数据:")
        print(df.head())
        print("Columns after calculating distance:", df.columns.tolist())

        # 计算每个城市的最大距离
        max_distances = df.groupby('code')['distance'].max()

        # 计算每个城市的影响函数参数a
        params = max_distances.apply(lambda d_max: 1 / np.log(d_max) if d_max > 0 else 0)
        params = params.reset_index().rename(columns={'distance': 'alpha'})
        print("Alpha值:")
        print(params.head())

        # 合并参数
        df = df.merge(params, on='code', how='left')
        print("After merging params:")
        print(df.head())
        print("Columns after merging params:", df.columns.tolist())

        # 应用新的影响函数 fx = a * log(d) + b (b = 0)
        df['influence'] = df.apply(lambda row: row['alpha'] * np.log(row['distance']) if row['distance'] > 0 else 0, axis=1)
        print("包含影响值的数据:")
        print(df.head())

        # 计算每个城市的grid_code数值总和
        total_sums = df.groupby('code')['grid_code'].sum().reset_index(name='total')
        print("Total sums:")
        print(total_sums.head())

        # 合并计算每个点位在城市中的占比，城市用code字段分组
        df = df.merge(total_sums, on='code')

        # 计算每个点位的占比
        df['proportion'] = df['grid_code'] / df['total']
        print("Grid sums and proportions:")
        print(df.head())

        # 计算每个点位的加权影响值
        df['weighted_influence'] = df['proportion'] * df['influence']
        print("包含加权影响值的数据:")
        print(df.head())

        # 计算HHI'
        df['squared_influence'] = df['weighted_influence'] ** 2
        HHI_prime = df.groupby('code')['squared_influence'].sum().reset_index()
        HHI_prime.columns = ['code', 'HHI_prime_index']
        print("HHI_prime index:")
        print(HHI_prime.head())

        # 合并数据
        output_df = df[['ENG_NAME', 'code', 'GID_3', 'TYPE_3', 'NAME_2', 'GID_2', 'TYPE_2', 'NAME_1', 'GID_1', 'TYPE_1']].drop_duplicates('code')
        output_df = output_df.merge(HHI_prime, on='code')

        # 输出到CSV文件
        output_file_name = f'HHI_CLCD_{year}_index.csv'
        output_file_path = os.path.join(folder_path, output_file_name)
        output_df.to_csv(output_file_path, index=False)

        # 打印完成信息
        print(f'计算完成，文件已保存: {output_file_name}')
