# -*- coding: utf-8 -*-
"""
mini_merge_from_folders_v6.py — 在 v5 基础上新增 城镇化率（县级优先，地级/省级回补）

来源：
- 县级：E:\data_share\县域城镇化率2000-2021年.xlsx
- 地级：E:\data_share\03-地级市-城镇化率2000-2022年.xlsx  （行政区划代码=地级码；如缺，则用省级码行）
- GDP/面积：E:\data_share\GDPland.csv（保持 GDP、行政区域土地面积_平方公里）

规则：
- 先按 [code_std, year] 接入县级 `城镇化率`；
- 对缺失的，以 CO2 表中的 地级码→省级码 作为键，用地级表的 `城镇化率` 补齐；
- 其他合并逻辑与 v5 一致；所有输出 UTF-8-SIG。
"""

from pathlib import Path
import pandas as pd
import re

# ================== 配置 ==================
YEAR_RANGE = (2000, 2020)
YEAR_COL = "year"
YEAR_TOL = 0  # 0=严格同年；>0=允许±tol年最近匹配

# ——你的真实路径——
CO2_DIR         = Path(r"E:\data_share\co2")
SPRAWL_POP_DIR  = Path(r"E:\data_share\urban sprawl measured by population\measure results")
SPRAWL_LAND_DIR = Path(r"E:\data_share\urban sprawl measured by land cover\measure results")
SPRAWL_ECON_DIR = Path(r"E:\data_share\urban sprawl measured by economic development\measure results")
POP_FILE        = Path(r"E:\data_share\population.xlsx")
COUNTY_DB_FILE  = Path(r"E:\data_share\GDPland.csv")

URBAN_COUNTY_FILE = Path(r"E:\data_share\县域城镇化率2000-2021年.xlsx")
URBAN_PREF_FILE   = Path(r"E:\data_share\03-地级市-城镇化率2000-2022年.xlsx")

OUT_PATH = Path("./panel_long.csv")
SAVE_INTERMEDIATE = True
EXPORT_UNMATCHED  = True
INTER_DIR = Path("./_inter_long")

GLOB = "*.csv"
ID_CANDIDATES = ["县级码", "区划码", "code", "GID_3"]
SPRAWL_VALUE_COL = "HHI_prime_index"

# ================== 工具函数 ==================
def _clean_header(x: str) -> str:
    s = str(x).replace('\xa0', ' ').replace('\u3000', ' ')
    return s.strip().lstrip('\ufeff')

def _read_csv_auto(p: Path) -> pd.DataFrame:
    last_err = None
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            df = pd.read_csv(p, encoding=enc, low_memory=False)
            df.columns = [_clean_header(c) for c in df.columns]
            return df
        except Exception as e:
            last_err = e
    raise last_err

def _read_excel_auto(p: Path) -> pd.DataFrame:
    read_kwargs = dict(sheet_name=0, dtype={
        "CO_ID": "string", "code": "string", "GID_3": "string",
        "区县代码": "string", "县域代码": "string", "编码ID": "string",
        "行政区划代码": "string"
    })
    try:
        df = pd.read_excel(p, engine="openpyxl", **read_kwargs)
    except Exception:
        df = pd.read_excel(p, **read_kwargs)
    df.columns = [_clean_header(c) for c in df.columns]
    return df

def _extract_year_from_path(path: Path):
    s = path.as_posix()
    years = re.findall(r"((?:19|20)\d{2})", s)
    for val in years:
        y = int(val)
        if YEAR_RANGE[0] <= y <= YEAR_RANGE[1]:
            return y
    return None

def _first_present(df: pd.DataFrame, cols):
    for c in cols:
        if c in df.columns:
            return c
    return None

def _normalize_code_string(x: str) -> str:
    s = str(x).strip().lstrip("\ufeff")
    s = re.sub(r"\.0$", "", s)
    s = re.sub(r"[^0-9]", "", s)
    return s

def _normalize_code_series(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip().str.lstrip("\ufeff")
    s = s.str.replace(r"\.0$", "", regex=True)
    s = s.str.replace(r"[^0-9]", "", regex=True)
    return s

def _ensure_code_std(df: pd.DataFrame) -> pd.DataFrame:
    id_col = _first_present(df, ID_CANDIDATES)
    if id_col is None:
        raise KeyError(f"未找到区划码列；候选: {ID_CANDIDATES}")
    if id_col != "code_std":
        df = df.rename(columns={id_col: "code_std"})
    df["code_std"] = df["code_std"].map(_normalize_code_string)
    return df

def _ensure_year(df: pd.DataFrame, file_path: Path) -> pd.DataFrame:
    if YEAR_COL in df.columns:
        yvals = pd.to_numeric(df[YEAR_COL], errors="coerce").dropna().astype(int).unique()
        if len(yvals) == 1 and YEAR_RANGE[0] <= yvals[0] <= YEAR_RANGE[1]:
            df[YEAR_COL] = int(yvals[0])
            return df
    y = _extract_year_from_path(file_path)
    if y is None:
        raise ValueError(f"无法解析年份：{file_path}")
    df[YEAR_COL] = int(y)
    return df

# ================== 加载函数（CO2/蔓延/人口/GDPland） ==================
def _list_csvs_recursively(folder: Path):
    if not folder.exists():
        raise FileNotFoundError(f"目录不存在: {folder}")
    files = sorted(folder.rglob(GLOB))
    if not files:
        raise FileNotFoundError(f"目录下未找到 CSV: {folder}")
    print(f"[扫描] {folder} 发现 CSV 数: {len(files)}")
    return files

def load_co2_folder(folder: Path) -> pd.DataFrame:
    frames = []
    for fp in _list_csvs_recursively(folder):
        df = _read_csv_auto(fp)
        df = _ensure_code_std(df)
        df = _ensure_year(df, fp)
        frames.append(df)
    co2 = pd.concat(frames, ignore_index=True)
    co2 = co2[(co2[YEAR_COL] >= YEAR_RANGE[0]) & (co2[YEAR_COL] <= YEAR_RANGE[1])]
    co2 = co2[co2["code_std"].str.len() > 0]
    agg = {}
    val_col = "co2_sum_aw" if "co2_sum_aw" in co2.columns else None
    if val_col: agg[val_col] = "sum"
    for c in co2.columns:
        if c not in {"code_std", YEAR_COL} | ({val_col} if val_col else set()):
            agg[c] = "first"
    co2 = co2.groupby(["code_std", YEAR_COL], as_index=False).agg(agg if agg else "first")
    print(f"[CO2] 行数: {len(co2)} | 年份范围: {co2[YEAR_COL].min()}–{co2[YEAR_COL].max()} | 列数: {co2.shape[1]}")
    if SAVE_INTERMEDIATE:
        INTER_DIR.mkdir(parents=True, exist_ok=True)
        co2.to_csv(INTER_DIR / "co2_long.csv", index=False, encoding="utf-8-sig")
    return co2

def load_sprawl_folder(folder: Path, out_var: str) -> pd.DataFrame:
    frames = []
    for fp in _list_csvs_recursively(folder):
        df = _read_csv_auto(fp)
        df = _ensure_code_std(df)
        val_col = None
        for c in [SPRAWL_VALUE_COL, SPRAWL_VALUE_COL.lower(), SPRAWL_VALUE_COL.upper(),
                  "HHI_prime", "H_prime", "index", "Index", "INDEX"]:
            if c in df.columns: val_col = c; break
        if val_col is None:
            raise KeyError(f"未找到蔓延结果列 {SPRAWL_VALUE_COL} 于 {fp}")
        df = df[["code_std", val_col]].rename(columns={val_col: out_var})
        df[out_var] = pd.to_numeric(df[out_var], errors="coerce")
        df = _ensure_year(df, fp)
        frames.append(df)
    res = pd.concat(frames, ignore_index=True)
    res = res.groupby(["code_std", YEAR_COL], as_index=False).agg({out_var: "mean"})
    print(f"[{out_var}] 行数: {len(res)} | 年份范围: {res[YEAR_COL].min()}–{res[YEAR_COL].max()} | 非缺: {(res[out_var].notna().mean()*100):.2f}%")
    if SAVE_INTERMEDIATE:
        INTER_DIR.mkdir(parents=True, exist_ok=True)
        res.to_csv(INTER_DIR / f"{out_var}_long.csv", index=False, encoding="utf-8-sig")
    return res

def load_population_xlsx(xlsx_path: Path) -> pd.DataFrame:
    if not xlsx_path.exists():
        raise FileNotFoundError(f"未找到人口文件: {xlsx_path}")
    df = _read_excel_auto(xlsx_path)
    id_col = next((c for c in ["CO_ID", "县级码", "区划码", "code", "GID_3"] if c in df.columns), None)
    if id_col is None: raise KeyError("population.xlsx 未找到 CO_ID（或等价列）")
    year_cols = [c for c in df.columns if re.fullmatch(r"\d{4}", str(c).strip()) and YEAR_RANGE[0] <= int(c) <= YEAR_RANGE[1]]
    if not year_cols: raise ValueError("population.xlsx 未识别到年份列")
    use = df[[id_col] + year_cols].copy()
    use[id_col] = _normalize_code_series(use[id_col])
    long = use.melt(id_vars=[id_col], value_vars=year_cols, var_name=YEAR_COL, value_name="population")
    long[YEAR_COL] = long[YEAR_COL].astype(int)
    long["population"] = pd.to_numeric(long["population"], errors="coerce")
    long = long.rename(columns={id_col: "code_std"})
    long = long.groupby(["code_std", YEAR_COL], as_index=False).agg({"population": "first"})
    if SAVE_INTERMEDIATE:
        INTER_DIR.mkdir(parents=True, exist_ok=True)
        long.to_csv(INTER_DIR / "population_long.csv", index=False, encoding="utf-8-sig")
    print(f"[population] 行数: {len(long)} | 年份范围: {long[YEAR_COL].min()}–{long[YEAR_COL].max()} | 非缺: {(long['population'].notna().mean()*100):.2f}%")
    return long

def load_county_db_excel(xlsx_path: Path) -> pd.DataFrame:
    """GDP/面积（支持 CSV/Excel）"""
    if not xlsx_path.exists():
        raise FileNotFoundError(f"未找到县域数据库文件: {xlsx_path}")
    df = _read_csv_auto(xlsx_path) if xlsx_path.suffix.lower() in {".csv", ".txt"} else _read_excel_auto(xlsx_path)
    year_col = next((c for c in ["年份", "year", "Year"] if c in df.columns), None)
    code_col = next((c for c in ["区县代码", "县级码", "区划码", "code", "GID_3"] if c in df.columns), None)
    gdp_col  = next((c for c in ["GDP", "地区生产总值", "GDP_现价", "GDP(现价)"] if c in df.columns), None)
    area_col = next((c for c in ["行政区域土地面积_平方公里", "行政区域土地面积(平方公里)", "陆地面积_平方公里", "土地面积_平方公里"] if c in df.columns), None)
    if not year_col or not code_col: raise KeyError("县域数据库缺少 年份 或 区县代码")
    if not gdp_col and not area_col: raise KeyError("县域数据库未找到 GDP 或 面积列")
    out = df[[year_col, code_col] + [c for c in [gdp_col, area_col] if c]].copy()
    out = out.rename(columns={
        year_col: "year", code_col: "code_std",
        **({gdp_col: "GDP"} if gdp_col else {}), **({area_col: "行政区域土地面积_平方公里"} if area_col else {})
    })
    out["code_std"] = _normalize_code_series(out["code_std"])
    out["year"] = pd.to_numeric(out["year"], errors="coerce").astype("Int64")
    if "GDP" in out.columns: out["GDP"] = pd.to_numeric(out["GDP"], errors="coerce")
    if "行政区域土地面积_平方公里" in out.columns:
        out["行政区域土地面积_平方公里"] = pd.to_numeric(out["行政区域土地面积_平方公里"], errors="coerce")
    out = out[(out["year"] >= YEAR_RANGE[0]) & (out["year"] <= YEAR_RANGE[1])]
    keep = ["code_std", "year"] + [c for c in ["GDP", "行政区域土地面积_平方公里"] if c in out.columns]
    out = out[keep].groupby(["code_std", "year"], as_index=False).agg({c: "first" for c in keep if c not in ["code_std", "year"]})
    if SAVE_INTERMEDIATE:
        INTER_DIR.mkdir(parents=True, exist_ok=True)
        out.to_csv(INTER_DIR / "county_db_long.csv", index=False, encoding="utf-8-sig")
    gdp_ok  = out["GDP"].notna().mean()*100 if "GDP" in out.columns else 0
    area_ok = out["行政区域土地面积_平方公里"].notna().mean()*100 if "行政区域土地面积_平方公里" in out.columns else 0
    print(f"[county_db] 行数: {len(out)} | 年份范围: {out['year'].min()}–{out['year'].max()} | GDP非缺: {gdp_ok:.2f}% | 面积非缺: {area_ok:.2f}%")
    return out

# ================== 城镇化率加载 ==================
def load_urban_county(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"未找到县级城镇化率：{path}")
    df = _read_excel_auto(path)
    year_col = next((c for c in ["年度", "年份", "year"] if c in df.columns), None)
    code_col = next((c for c in ["县域代码", "区县代码", "编码ID", "code", "GID_3"] if c in df.columns), None)
    rate_col = next((c for c in ["城镇化率", "城镇化率(%)", "城镇化率_值"] if c in df.columns), None)
    if not (year_col and code_col and rate_col):
        raise KeyError("县级城镇化率缺列（需要：年度/年份、县域代码/编码ID、城镇化率）")
    out = df[[year_col, code_col, rate_col]].rename(
        columns={year_col: "year", code_col: "code_std", rate_col: "城镇化率"}
    )
    out["code_std"] = _normalize_code_series(out["code_std"])
    out["year"] = pd.to_numeric(out["year"], errors="coerce").astype("Int64")
    out["城镇化率"] = pd.to_numeric(out["城镇化率"], errors="coerce")

    # 百分比转小数（只对非缺失做除以100）
    out.loc[out["城镇化率"].notna(), "城镇化率"] = out.loc[out["城镇化率"].notna(), "城镇化率"] / 100

    out = out[(out["year"] >= YEAR_RANGE[0]) & (out["year"] <= YEAR_RANGE[1])]
    out = out.groupby(["code_std", "year"], as_index=False).agg({"城镇化率": "first"})
    if SAVE_INTERMEDIATE:
        INTER_DIR.mkdir(parents=True, exist_ok=True)
        out.to_csv(INTER_DIR / "urban_county_long.csv", index=False, encoding="utf-8-sig")
    print(f"[urban_county] 行数: {len(out)} | 年份范围: {out['year'].min()}–{out['year'].max()} | 非缺: {(out['城镇化率'].notna().mean()*100):.2f}%")
    return out


def load_urban_pref(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"未找到地级城镇化率：{path}")
    df = _read_excel_auto(path)
    code_col = next((c for c in ["行政区划代码", "地级码", "GID_2", "省级码", "GID_1"] if c in df.columns), None)
    year_col = next((c for c in ["年份", "年度", "year"] if c in df.columns), None)
    rate_col = next((c for c in ["城镇化率", "城镇化率(%)", "城镇化率_值"] if c in df.columns), None)
    if not (code_col and year_col and rate_col):
        raise KeyError("地级城镇化率缺列（需要：行政区划代码、年份、城镇化率）")
    out = df[[code_col, year_col, rate_col]].rename(
        columns={code_col: "pref_code", year_col: "year", rate_col: "城镇化率_pref"}
    )
    out["pref_code"] = _normalize_code_series(out["pref_code"])
    out["year"] = pd.to_numeric(out["year"], errors="coerce").astype("Int64")
    out["城镇化率_pref"] = pd.to_numeric(out["城镇化率_pref"], errors="coerce")

    # 判断是否为百分数（最大值大于1则整体除以100）
    if out["城镇化率_pref"].max(skipna=True) > 1:
        out.loc[out["城镇化率_pref"].notna(), "城镇化率_pref"] = \
            out.loc[out["城镇化率_pref"].notna(), "城镇化率_pref"] / 100

    out = out[(out["year"] >= YEAR_RANGE[0]) & (out["year"] <= YEAR_RANGE[1])]
    out = out.groupby(["pref_code", "year"], as_index=False).agg({"城镇化率_pref": "first"})
    if SAVE_INTERMEDIATE:
        INTER_DIR.mkdir(parents=True, exist_ok=True)
        out.to_csv(INTER_DIR / "urban_pref_long.csv", index=False, encoding="utf-8-sig")
    print(f"[urban_pref] 行数: {len(out)} | 年份范围: {out['year'].min()}–{out['year'].max()} | 非缺: {(out['城镇化率_pref'].notna().mean()*100):.2f}%")
    return out


# ================== 诊断 / 近邻函数（与 v5 相同） ==================
def _coverage(base_keys: pd.DataFrame, other, name: str):
    if other is None or not isinstance(other, pd.DataFrame) or other.empty:
        print(f"[覆盖] {name}: 空，跳过")
        return
    merged = base_keys.merge(other[["code_std", YEAR_COL]].drop_duplicates(),
                             on=["code_std", YEAR_COL], how="left", indicator=True)
    hit = (merged["_merge"] == "both").sum()
    total = len(merged)
    print(f"[覆盖] {name}: 与 CO2 键匹配 {hit}/{total} = {(hit/total*100):.2f}%")

def _nearest_year_map(base_keys: pd.DataFrame, addon: pd.DataFrame, var: str, tol: int) -> pd.DataFrame:
    bk = base_keys[["code_std", YEAR_COL]].drop_duplicates().sort_values(["code_std", YEAR_COL])
    ad = addon[["code_std", YEAR_COL, var]].drop_duplicates().sort_values(["code_std", YEAR_COL])
    return pd.merge_asof(bk, ad, by="code_std", on=YEAR_COL, direction="nearest", tolerance=tol)

# ================== 主流程 ==================
def main():
    co2     = load_co2_folder(CO2_DIR)
    sp_pop  = load_sprawl_folder(SPRAWL_POP_DIR,  "sprawl_pop")
    sp_land = load_sprawl_folder(SPRAWL_LAND_DIR, "sprawl_land")
    sp_econ = load_sprawl_folder(SPRAWL_ECON_DIR, "sprawl_econ")
    pop     = load_population_xlsx(POP_FILE)
    county  = load_county_db_excel(COUNTY_DB_FILE)

    # 城镇化率
    urban_c = load_urban_county(URBAN_COUNTY_FILE)  # 县级
    urban_p = load_urban_pref(URBAN_PREF_FILE)      # 地级/省级（行政区划代码）

    base_keys = co2[["code_std", YEAR_COL]].drop_duplicates()
    _coverage(base_keys, sp_pop,  "sprawl_pop")
    _coverage(base_keys, sp_land, "sprawl_land")
    _coverage(base_keys, sp_econ, "sprawl_econ")
    _coverage(base_keys, pop,     "population")
    _coverage(base_keys, county,  "county_db")
    _coverage(base_keys, urban_c, "urban_county")

    # 先合并所有严同年变量
    merged = (co2
        .merge(sp_pop,  on=["code_std", YEAR_COL], how="left")
        .merge(sp_land, on=["code_std", YEAR_COL], how="left")
        .merge(sp_econ, on=["code_std", YEAR_COL], how="left")
        .merge(pop,     on=["code_std", YEAR_COL], how="left")
        .merge(county,  on=["code_std", YEAR_COL], how="left")
        .merge(urban_c, on=["code_std", YEAR_COL], how="left")  # 先用县级城镇化率
    )

    # ============ 用地级/省级回补城镇化率 ============
    # 构造回退键：优先 地级码（或 GID_2），若无/为0 则用 省级码（或 GID_1）
    def _pick_pref_code(row):
        for cand in ["地级码", "GID_2"]:
            if cand in row and str(row[cand]).strip() not in ("", "0", "nan"):
                return _normalize_code_string(row[cand])
        for cand in ["省级码", "GID_1"]:
            if cand in row and str(row[cand]).strip() not in ("", "0", "nan"):
                return _normalize_code_string(row[cand])
        return ""
    if "城镇化率" not in merged.columns:
        merged["城镇化率"] = pd.NA
    merged["_pref_key"] = merged.apply(_pick_pref_code, axis=1)
    # 合并地级表
    merged = merged.merge(urban_p.rename(columns={"pref_code":"_pref_key"}),
                          on=["_pref_key", "year"], how="left")
    # 回填
    if "城镇化率_pref" in merged.columns:
        merged["城镇化率"] = merged["城镇化率"].fillna(merged["城镇化率_pref"])
        merged = merged.drop(columns=["城镇化率_pref"])
    merged = merged.drop(columns=["_pref_key"])

    # 排序与导出
    merged = merged.sort_values(["code_std", YEAR_COL]).reset_index(drop=True)

    if EXPORT_UNMATCHED:
        INTER_DIR.mkdir(parents=True, exist_ok=True)
        for name, add in [("urban_county", urban_c)]:
            addk = add[["code_std", YEAR_COL]].drop_duplicates()
            left = base_keys.merge(addk, on=["code_std", YEAR_COL], how="left", indicator=True)
            miss = left[left["_merge"]=="left_only"][["code_std", YEAR_COL]]
            miss.to_csv(INTER_DIR / f"unmatched_{name}_in_co2.csv", index=False, encoding="utf-8-sig")

    merged.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    # 汇总
    print(f"[OK] 合并完成 -> {OUT_PATH}")
    print(f"  行数: {len(merged)} | 实体数: {merged['code_std'].nunique()}")
    for v in ["sprawl_pop","sprawl_land","sprawl_econ","population","GDP","行政区域土地面积_平方公里","城镇化率"]:
        if v in merged.columns:
            print(f"  缺失率 {v}: {merged[v].isna().mean()*100:.2f}%")

if __name__ == "__main__":
    main()
