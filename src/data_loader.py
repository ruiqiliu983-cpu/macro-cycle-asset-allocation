"""
数据获取与清洗模块
使用 akshare 获取中国宏观经济数据和资产价格数据
"""
import pandas as pd
import numpy as np
import akshare as ak
from pathlib import Path
from datetime import datetime

DATA_DIR = Path(__file__).parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"


# ============================================================
# 宏观经济数据获取
# ============================================================

def fetch_pmi(start_date: str = "2010-01") -> pd.DataFrame:
    """获取中国制造业PMI月度数据"""
    try:
        df = ak.macro_china_pmi()
        df = df.rename(columns={"日期": "date", "制造业-Loss PMI": "pmi"})
        df["date"] = pd.to_datetime(df["date"])
        df = df[df["date"] >= start_date].set_index("date")[["pmi"]]
        return df.astype(float)
    except Exception as e:
        print(f"[WARN] PMI数据获取失败: {e}, 尝试备用方式")
        return _load_backup("pmi")


def fetch_cpi(start_date: str = "2010-01") -> pd.DataFrame:
    """获取CPI同比月度数据"""
    try:
        df = ak.macro_china_cpi()
        df["date"] = pd.to_datetime(df["日期"])
        df = df[df["date"] >= start_date].set_index("date")
        df = df[["全国-当月"]].rename(columns={"全国-当月": "cpi_yoy"})
        return df.astype(float)
    except Exception as e:
        print(f"[WARN] CPI数据获取失败: {e}")
        return _load_backup("cpi")


def fetch_social_financing(start_date: str = "2010-01") -> pd.DataFrame:
    """获取社会融资规模增量月度数据"""
    try:
        df = ak.macro_china_shrzgm()
        df["date"] = pd.to_datetime(df["月份"])
        df = df[df["date"] >= start_date].set_index("date")
        df = df[["其中-人民币贷款"]].rename(columns={"其中-人民币贷款": "social_finance"})
        return df.astype(float)
    except Exception as e:
        print(f"[WARN] 社融数据获取失败: {e}")
        return _load_backup("social_finance")


def fetch_interest_rate(start_date: str = "2010-01") -> pd.DataFrame:
    """获取10年期国债收益率"""
    try:
        df = ak.bond_china_yield(start_date=start_date.replace("-", ""))
        df["date"] = pd.to_datetime(df["日期"])
        df = df.set_index("date")[["中债国债到期收益率:10年"]]
        df = df.rename(columns={"中债国债到期收益率:10年": "bond_yield_10y"})
        # 转为月频（取月末值）
        df = df.resample("M").last()
        return df.astype(float)
    except Exception as e:
        print(f"[WARN] 利率数据获取失败: {e}")
        return _load_backup("interest_rate")


def fetch_m2(start_date: str = "2010-01") -> pd.DataFrame:
    """获取M2同比增速"""
    try:
        df = ak.macro_china_money_supply()
        df["date"] = pd.to_datetime(df["月份"])
        df = df[df["date"] >= start_date].set_index("date")
        df = df[["M2-同比增长"]].rename(columns={"M2-同比增长": "m2_yoy"})
        return df.astype(float)
    except Exception as e:
        print(f"[WARN] M2数据获取失败: {e}")
        return _load_backup("m2")


def fetch_ppi(start_date: str = "2010-01") -> pd.DataFrame:
    """获取PPI同比月度数据"""
    try:
        df = ak.macro_china_ppi()
        df["date"] = pd.to_datetime(df["日期"])
        df = df[df["date"] >= start_date].set_index("date")
        df = df[["当月"]].rename(columns={"当月": "ppi_yoy"})
        return df.astype(float)
    except Exception as e:
        print(f"[WARN] PPI数据获取失败: {e}")
        return _load_backup("ppi")


def get_all_macro_data(start_date: str = "2010-01") -> pd.DataFrame:
    """汇总所有宏观经济指标，返回对齐后的月度DataFrame"""
    print("正在获取宏观经济数据...")

    datasets = {
        "pmi": fetch_pmi(start_date),
        "cpi": fetch_cpi(start_date),
        "ppi": fetch_ppi(start_date),
        "social_finance": fetch_social_financing(start_date),
        "interest_rate": fetch_interest_rate(start_date),
        "m2": fetch_m2(start_date),
    }

    # 合并所有数据
    macro_df = pd.DataFrame()
    for name, df in datasets.items():
        if df is not None and not df.empty:
            macro_df = macro_df.join(df, how="outer") if not macro_df.empty else df
            print(f"  ✓ {name}: {len(df)} 条记录")
        else:
            print(f"  ✗ {name}: 获取失败")

    # 前向填充缺失值（最多填3期）
    macro_df = macro_df.ffill(limit=3)
    macro_df = macro_df.dropna()

    print(f"合并后: {len(macro_df)} 条月度记录, 时间范围 {macro_df.index[0]:%Y-%m} ~ {macro_df.index[-1]:%Y-%m}")

    # 保存处理后数据
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    macro_df.to_csv(PROCESSED_DIR / "macro_data.csv")

    return macro_df


# ============================================================
# 资产价格数据获取
# ============================================================

def fetch_asset_prices(start_date: str = "2010-01-01") -> pd.DataFrame:
    """获取四类资产的价格/收益数据"""
    print("正在获取资产价格数据...")
    assets = {}

    # 1. 沪深300（权益）
    try:
        df = ak.stock_zh_index_daily(symbol="sh000300")
        df["date"] = pd.to_datetime(df["date"])
        df = df[df["date"] >= start_date].set_index("date")
        assets["equity"] = df["close"]
        print(f"  ✓ 沪深300: {len(df)} 条记录")
    except Exception as e:
        print(f"  ✗ 沪深300获取失败: {e}")

    # 2. 中证国债指数（债券）—— 使用国债ETF或收益率反推
    try:
        df = ak.bond_china_yield(start_date=start_date.replace("-", ""))
        df["date"] = pd.to_datetime(df["日期"])
        df = df.set_index("date")
        # 用10年期国债收益率反推债券价格指数（简化：久期假设7年）
        duration = 7
        yields = df["中债国债到期收益率:10年"].astype(float)
        yield_change = yields.diff() / 100
        bond_return = -duration * yield_change
        bond_price = (1 + bond_return).cumprod() * 100
        assets["bond"] = bond_price
        print(f"  ✓ 国债指数(模拟): {len(bond_price)} 条记录")
    except Exception as e:
        print(f"  ✗ 国债指数获取失败: {e}")

    # 3. 南华商品指数（商品）
    try:
        df = ak.futures_nh_index_symbol_table()
        nh_df = ak.futures_nh_price(symbol="南华综合指数")
        nh_df["date"] = pd.to_datetime(nh_df["date"])
        nh_df = nh_df[nh_df["date"] >= start_date].set_index("date")
        assets["commodity"] = nh_df["value"]
        print(f"  ✓ 南华商品指数: {len(nh_df)} 条记录")
    except Exception as e:
        print(f"  ✗ 南华商品获取失败: {e}")
        # 备用：使用CRB指数或其他商品指标
        try:
            df = ak.futures_main_sina(symbol="AU0", start_date=start_date.replace("-", ""))
            df["date"] = pd.to_datetime(df["日期"])
            df = df.set_index("date")
            assets["commodity"] = df["收盘价"]
            print(f"  ✓ 商品指数(备用黄金): {len(df)} 条记录")
        except:
            pass

    # 4. 货币基金收益率（现金）—— 使用余额宝7日年化模拟
    try:
        # 简化处理：假设货币基金年化2.5%（历史均值）
        if "equity" in assets:
            date_range = assets["equity"].index
            daily_rate = 0.025 / 252
            cash_price = pd.Series(
                100 * (1 + daily_rate) ** np.arange(len(date_range)),
                index=date_range,
                name="cash"
            )
            assets["cash"] = cash_price
            print(f"  ✓ 货币基金(模拟): {len(cash_price)} 条记录")
    except Exception as e:
        print(f"  ✗ 货币基金获取失败: {e}")

    # 合并为DataFrame
    prices = pd.DataFrame(assets)
    prices = prices.ffill().dropna()

    # 转换为月频收益率
    monthly_prices = prices.resample("M").last()
    monthly_returns = monthly_prices.pct_change().dropna()

    print(f"资产数据合并完成: {len(monthly_returns)} 个月度观测, 时间范围 {monthly_returns.index[0]:%Y-%m} ~ {monthly_returns.index[-1]:%Y-%m}")

    # 保存
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    monthly_prices.to_csv(PROCESSED_DIR / "asset_prices_monthly.csv")
    monthly_returns.to_csv(PROCESSED_DIR / "asset_returns_monthly.csv")

    return monthly_prices, monthly_returns


# ============================================================
# 辅助函数
# ============================================================

def _load_backup(name: str) -> pd.DataFrame:
    """从本地备份加载数据"""
    path = RAW_DIR / f"{name}_backup.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    return pd.DataFrame()


def load_processed_data():
    """加载已处理的数据（避免重复API调用）"""
    macro_path = PROCESSED_DIR / "macro_data.csv"
    prices_path = PROCESSED_DIR / "asset_prices_monthly.csv"
    returns_path = PROCESSED_DIR / "asset_returns_monthly.csv"

    if all(p.exists() for p in [macro_path, prices_path, returns_path]):
        macro = pd.read_csv(macro_path, index_col=0, parse_dates=True)
        prices = pd.read_csv(prices_path, index_col=0, parse_dates=True)
        returns = pd.read_csv(returns_path, index_col=0, parse_dates=True)
        return macro, prices, returns

    raise FileNotFoundError("处理后的数据不存在，请先运行数据获取")


if __name__ == "__main__":
    macro = get_all_macro_data()
    prices, returns = fetch_asset_prices()
    print("\n数据获取完成!")
    print(f"宏观数据: {macro.shape}")
    print(f"资产价格: {prices.shape}")
    print(f"资产收益: {returns.shape}")
