# -*- coding: utf-8 -*-
"""
MEIC yearly .nc (WGS84) -> 县级“面积分配值”加权求和 (area-weighted sum)
- 自动选择 .nc 主变量（优先匹配 co2/emission/emis）
- 读值在 WGS84，经纬度；相交与面积在等面积投影（中国 Albers）中完成
- 输出长表 CSV：year, county_id, co2_sum_aw, ...
"""

import os
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box, Polygon
from shapely.prepared import prep
from tqdm import tqdm

import rasterio
from rasterio.windows import from_bounds
from rasterio.transform import xy as transform_xy

import xarray as xr
import rioxarray as rxr
from pyproj import Transformer


# ================= 配置区（按需修改） =================
INPUT_DIR  = r"C:\Users\wang zihan\Desktop\data_share\carbon emissions\2020"            # MEIC 年度 .nc 目录
SHAPEFILE  = r"C:\Users\wang zihan\Desktop\data_share\中国行政区划shp数据-2023年2月12日版\2022年\2022年县级\县级.shp"   # 县级边界
OUTPUT_CSV = r"C:\Users\wang zihan\Desktop\data_share\co2\co2_2020.csv"

# .nc 主变量名优先关键字（忽略大小写）
NC_VAR_PREFER = ["co2", "emission", "emis"]

# nodata 兜底（若 .nc/GeoTIFF 中无 nodata）
FALLBACK_NODATA = -9999

# 栅格 CRS（原始为 WGS84），若 .nc 缺 CRS 时可强制写入
FORCE_RASTER_CRS = "EPSG:4326"

# 面积/相交计算所用：等面积投影（中国 Albers，单位米）
# 经典参数（WGS84 椭球）：经常用于中国全国尺度等面积分析
CHINA_ALBERS = (
    "+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 "
    "+lon_0=105 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
)
# =====================================================


def parse_year(fname: str):
    """从文件名中解析年份（优先匹配 4 位年）"""
    base = os.path.basename(fname)
    m = re.search(r"(19|20)\d{2}", base)
    return int(m.group(0)) if m else None
def get_nc_main_var(ds: xr.Dataset):
    """
    选择用于栅格化的数据变量：
    - 优先二维变量（包含 co2/emission/emis 的关键词）
    - 若不存在二维变量，但存在 GMTEngine 风格的一维展平变量 `z(xysize)`，
      且同时提供 x_range/y_range/dimension，则选用 z。
    """
    def ok2d(vname):
        v = ds[vname]
        if v.ndim != 2:
            return False
        bad = {"lon","longitude","lat","latitude","time","crs","band","mask","x","y"}
        return (vname.lower() not in bad) and (not vname.lower().endswith("_range"))

    prefer2d = [v for v in ds.data_vars
                if ok2d(v) and any(k.lower() in v.lower() for k in NC_VAR_PREFER)]
    if prefer2d:
        return prefer2d[0]

    cands2d = [v for v in ds.data_vars if ok2d(v)]
    if cands2d:
        cands2d.sort(key=lambda n: ds[n].size, reverse=True)
        return cands2d[0]

    # 兼容 GMTEngine：z(xysize) + x_range/y_range/dimension
    if "z" in ds.data_vars and ds["z"].ndim == 1 and "xysize" in ds["z"].dims \
       and all(k in ds.variables for k in ("x_range","y_range","dimension")):
        return "z"

    raise ValueError("未找到可用变量：既无二维栅格变量，也无 GMTEngine 的 z(xysize) 结构。")
def nc_to_temp_geotiff(nc_path: str) -> str:
    """
    将 .nc 转为临时 GeoTIFF（WGS84）：
    - 若为常规二维变量：按 1D lon/lat 坐标或 range 构造
    - 若为 GMTEngine 一维展平 z(xysize)：用 dimension/x_range/y_range/spacing 还原为 2D (ny,nx)
      并构造 1D x/y 坐标（像元中心），y 坐标按从北到南递减，便于影像北朝上
    """
    ds = xr.open_dataset(nc_path)
    var_name = get_nc_main_var(ds)
    da = ds[var_name]

    # nodata / 填充值
    fv = da.attrs.get("_FillValue", None)
    nd = da.attrs.get("nodata_value", None)
    if fv is not None:
        da = da.where(da != fv)

    # ---------- 情况 A：常规二维 ----------
    if da.ndim == 2:
        y_dim, x_dim = da.dims
        nx = da.sizes[x_dim]
        ny = da.sizes[y_dim]

        # 尝试取 1D x/y 坐标；不行就从 *_range 均匀生成像元中心
        def _get_1d(vals, target_len):
            return (np.asarray(vals) if (vals is not None and np.ndim(vals) == 1 and len(vals) == target_len) else None)

        x_vals = None
        for k in [x_dim, "lon", "longitude", "x"]:
            if k in da.coords:
                x_vals = _get_1d(da.coords[k].values, nx);  break
            if k in ds.variables:
                x_vals = _get_1d(ds[k][:], nx);            break

        y_vals = None
        for k in [y_dim, "lat", "latitude", "y"]:
            if k in da.coords:
                y_vals = _get_1d(da.coords[k].values, ny);  break
            if k in ds.variables:
                y_vals = _get_1d(ds[k][:], ny);            break

        if (x_vals is None or y_vals is None) and ("x_range" in ds.variables and "y_range" in ds.variables):
            x_min, x_max = float(ds["x_range"][0]), float(ds["x_range"][-1])
            y_min, y_max = float(ds["y_range"][0]), float(ds["y_range"][-1])
            dx = (x_max - x_min) / nx
            dy = (y_max - y_min) / ny
            x_vals = np.linspace(x_min + dx/2, x_max - dx/2, nx) if x_vals is None else x_vals
            # 影像北朝上：y 从大到小（北->南）
            y_vals = np.linspace(y_max - dy/2, y_min + dy/2, ny) if y_vals is None else y_vals

        if x_vals is None or y_vals is None:
            raise ValueError(f"无法识别二维变量 {var_name} 的 1D x/y 坐标。")

        da = da.assign_coords({x_dim: x_vals, y_dim: y_vals}).rename({x_dim: "x", y_dim: "y"})
        da = da.rio.write_crs("EPSG:4326", inplace=False)
        da = da.rio.write_nodata(np.nan if nd is None else nd, encoded=True)

        tmp = tempfile.NamedTemporaryFile(suffix=".tif", delete=False); tmp.close()
        da.rio.to_raster(tmp.name)
        ds.close()
        return tmp.name

    # ---------- 情况 B：GMTEngine 一维展平 z(xysize) ----------
    # 需要：dimension=[nx,ny], x_range=[xmin,xmax], y_range=[ymin,ymax], spacing=[dx,dy]
    if da.ndim == 1 and "xysize" in da.dims and all(k in ds.variables for k in ("dimension","x_range","y_range")):
        dim = np.asarray(ds["dimension"][:]).astype(int).ravel()
        if dim.size != 2:
            raise ValueError("dimension 不是长度为 2 的数组。")
        nx, ny = int(dim[0]), int(dim[1])
        x_min, x_max = float(ds["x_range"][0]), float(ds["x_range"][-1])
        y_min, y_max = float(ds["y_range"][0]), float(ds["y_range"][-1])

        # 步长（若无 spacing 也能算）
        if "spacing" in ds.variables:
            sp = np.asarray(ds["spacing"][:]).astype(float).ravel()
            dx, dy = float(abs(sp[0])), float(abs(sp[1]))
        else:
            dx = (x_max - x_min) / nx
            dy = (y_max - y_min) / ny

        # node_offset: 1=像元中心 (pixel registration), 0=网格线 (gridline)
        node_offset = int(da.attrs.get("node_offset", 1))
        if node_offset == 1:
            x_vals = np.linspace(x_min + dx/2, x_max - dx/2, nx)
            # 北朝上：y 从大到小
            y_vals = np.linspace(y_max - dy/2, y_min + dy/2, ny)
        else:
            # gridline 情况：用网格线转为近似像元中心（向内半格）
            x_vals = np.linspace(x_min + dx/2, x_max - dx/2, nx)
            y_vals = np.linspace(y_max - dy/2, y_min + dy/2, ny)

        # 还原 2D：假定 x 为快变维（C-order 展平），reshape 为 (ny, nx)
        z2d = np.asarray(da.values).reshape((ny, nx), order="C")

        # 构造 DataArray，维度名标准化为 y/x
        da2 = xr.DataArray(
            z2d,
            dims=("y", "x"),
            coords={"x": x_vals, "y": y_vals},
            name=var_name,
            attrs=da.attrs
        )

        # 写 CRS / nodata 并导出
        da2 = da2.rio.write_crs("EPSG:4326", inplace=False)
        da2 = da2.rio.write_nodata(np.nan if nd is None else nd, encoded=True)

        tmp = tempfile.NamedTemporaryFile(suffix=".tif", delete=False); tmp.close()
        da2.rio.to_raster(tmp.name)
        ds.close()
        return tmp.name

    raise ValueError("未识别的 NetCDF 结构：既不是二维栅格，也不是 GMTEngine 的 z(xysize)。")



def choose_id_field(gdf: gpd.GeoDataFrame) -> str:
    """挑选一个县级唯一标识字段（若无，则回退 index）"""
    for cand in ["id", "ID", "county_id", "COUNTY_ID", "adcode", "ADM_CODE", "code", "Code", "NAME", "name"]:
        if cand in gdf.columns:
            return cand
    if gdf.index.name:
        return gdf.index.name
    gdf.reset_index(inplace=True)
    return "index"


def pixel_polygon_wgs84(transform, row, col) -> Polygon:
    """用栅格 transform 在 WGS84 下构造像元 polygon（左上/右下角）"""
    x_left, y_top    = transform_xy(transform, row, col, offset="ul")
    x_right, y_bottom= transform_xy(transform, row, col, offset="lr")
    # 注意：WGS84 单位是度，此处仅生成几何壳，真正面积/相交会在等面积投影下进行
    return box(x_left, y_bottom, x_right, y_top)


def area_weighted_sum_for_poly(
    src: rasterio.io.DatasetReader,
    poly_wgs84,
    transformer_to_equal,  # WGS84 -> 等面积
    transformer_to_wgs84,  # 等面积 -> WGS84（用于取窗口边界时不需要，此处备用）
    nodata_val
):
    """
    对单个县 polygon 做面积加权求和：
    - 用县在 WGS84 下的外接框裁剪窗口（rasterio window）
    - 对窗口内像元逐个：
      * 以 WGS84 生成像元 polygon
      * 将像元 polygon & 县 polygon 同时投影到等面积坐标系
      * 计算相交面积/像元面积 -> 权重
      * 累加：像元值 * 权重
    """
    # 1) 用 WGS84 bounds 取窗口
    minx, miny, maxx, maxy = poly_wgs84.bounds
    window = from_bounds(minx, miny, maxx, maxy, src.transform)

    # 2) 读取窗口数据（单波段）
    arr = src.read(1, window=window, masked=False)
    row_off, col_off = int(window.row_off), int(window.col_off)

    # 3) nodata / nan 掩膜
    if nodata_val is not None:
        mask_nodata = (arr == nodata_val)
    else:
        mask_nodata = np.zeros_like(arr, dtype=bool)
    mask_nodata |= np.isnan(arr)

    # 4) 预处理：将县 polygon 投影到等面积（一次性）
    def _proj_geom_to_equal(g):
        if g.is_empty:
            return g
        # 坐标批量转换
        x, y = g.exterior.coords.xy if g.geom_type == "Polygon" else ([], [])
        return shapely_transform_geom(g, transformer_to_equal)

    # 比起逐点改坐标，更稳妥地用 shapely.ops.transform
    from shapely.ops import transform as shp_transform

    def shapely_transform_geom(geom, transformer):
        return shp_transform(lambda x, y, z=None: transformer.transform(x, y), geom)

    poly_equal = shapely_transform_geom(poly_wgs84, transformer_to_equal)
    poly_equal_prep = prep(poly_equal)

    total = 0.0
    height, width = arr.shape

    for r in range(height):
        for c in range(width):
            if mask_nodata[r, c]:
                continue

            # 5) 该像元在 WGS84 下的 polygon
            pix_wgs84 = pixel_polygon_wgs84(src.transform, r + row_off, c + col_off)
            # 快速排除：WGS84 下 bbox 若完全不相交，等面积下也不会相交
            if not pix_wgs84.intersects(poly_wgs84):
                continue

            # 6) 将像元 polygon 投影到等面积
            pix_equal = shapely_transform_geom(pix_wgs84, transformer_to_equal)

            # 7) 相交（等面积）
            if not poly_equal_prep.intersects(pix_equal):
                continue
            inter = poly_equal.intersection(pix_equal)
            if inter.is_empty:
                continue

            inter_area = inter.area
            if inter_area <= 0:
                continue
            pix_area = pix_equal.area
            if pix_area <= 0:
                continue

            frac = inter_area / pix_area
            total += float(arr[r, c]) * frac

    return total


def main():
    in_dir = Path(INPUT_DIR)
    shp_path = Path(SHAPEFILE)

    assert in_dir.exists(), f"输入目录不存在：{in_dir}"
    assert shp_path.exists(), f"县级 shp 不存在：{shp_path}"

    # 读取县级（任意 CRS 均可）
    gdf = gpd.read_file(shp_path)
    id_field = choose_id_field(gdf)

    # 准备坐标转换器：
    # - 若县级不是 WGS84，则先转 WGS84（用于裁窗口）
    if gdf.crs is None:
        raise ValueError("县级.shp 缺少 CRS，请写入坐标系（WGS84/其他）")
    gdf_wgs84 = gdf.to_crs("EPSG:4326")
    gdf_attrs = gdf_wgs84.drop(columns="geometry")  # 或 gdf.drop(columns="geometry")，看你用哪个变量名

    # - WGS84 <-> 等面积
    to_equal = Transformer.from_crs("EPSG:4326", CHINA_ALBERS, always_xy=True)
    to_wgs84 = Transformer.from_crs(CHINA_ALBERS, "EPSG:4326", always_xy=True)

    # 收集所有 .nc
    files = sorted(list(in_dir.glob("*.nc")))
    if not files:
        print("未找到 .nc 文件")
        return

    records = []

    for f in tqdm(files, desc="Processing MEIC yearly .nc"):
        year = parse_year(f.name)

        # 1) .nc -> 临时 GeoTIFF（带 WGS84/nodata）
        tif_path = nc_to_temp_geotiff(str(f))

        with rasterio.open(tif_path) as src:
            # 若栅格无 CRS，强制设为 WGS84（只有在写 tiff 时没写上的情况）
            if src.crs is None and FORCE_RASTER_CRS:
                raise ValueError("临时栅格无 CRS，请检查 .nc 或 FORCE_RASTER_CRS 设置")

            nodata_val = src.nodata
            if nodata_val is None:
                nodata_val = FALLBACK_NODATA

            # 2) 逐县统计
            for idx, row in gdf_wgs84.iterrows():
                geom_wgs84 = row.geometry
                if geom_wgs84 is None or geom_wgs84.is_empty:
                    continue

                val_sum = area_weighted_sum_for_poly(
                    src=src,
                    poly_wgs84=geom_wgs84,
                    transformer_to_equal=to_equal,
                    transformer_to_wgs84=to_wgs84,
                    nodata_val=nodata_val
                )
                # row 是 gdf_wgs84.iterrows() 的当前行
                geom_wgs84 = row.geometry
                if geom_wgs84 is None or geom_wgs84.is_empty:
                    continue

                val_sum = area_weighted_sum_for_poly(
                    src=src,
                    poly_wgs84=geom_wgs84,
                    transformer_to_equal=to_equal,
                    transformer_to_wgs84=to_wgs84,
                    nodata_val=nodata_val
                )

                # 取出该县在 shapefile 中的全部属性（除 geometry）
                row_attrs = gdf_attrs.loc[idx].to_dict()

                rec = {
                    "year": year,
                    "src_file": f.name,
                    "co2_sum_aw": float(val_sum),  # 面积加权总和
                }
                # 合并：把 shapefile 的所有原始字段都带上
                rec.update(row_attrs)

                records.append(rec)



        # 清理临时 tif
        try:
            os.remove(tif_path)
        except Exception:
            pass

    out = pd.DataFrame.from_records(records)

    # 你想要的主键字段（若之前用 choose_id_field 选过 id_field，也会包含在 gdf_attrs 里）
    front = ["year", "src_file", "co2_sum_aw"]
    # 其余全部按 shapefile 原字段顺序展示
    other_cols = [c for c in gdf_attrs.columns if c not in front]

    out = out[front + other_cols]  # 如需把 id_field 放更靠前，也可插入
    out.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    print(f"完成：{OUTPUT_CSV}")


if __name__ == "__main__":
    main()
