"""
主流场内 ETF 参考映射表
严格区分：
- exact: 精确跟踪该指数
- proxy: 近似跟踪对应行业指数（口径与申万一级行业存在细微差异，仅供参考）
- none:  市场上暂无高流动性纯单一行业 ETF
"""

from __future__ import annotations

ETF_MAP: dict[str, dict[str, str]] = {
    # 6 大核心宽基（精确跟踪）
    "000300.SH": {"code": "510300.SH", "name": "沪深300ETF", "match": "exact", "note": "精确跟踪沪深300"},
    "000905.SH": {"code": "510500.SH", "name": "中证500ETF", "match": "exact", "note": "精确跟踪中证500"},
    "000852.SH": {"code": "512100.SH", "name": "中证1000ETF", "match": "exact", "note": "精确跟踪中证1000"},
    "399006.SZ": {"code": "159915.SZ", "name": "创业板ETF", "match": "exact", "note": "精确跟踪创业板指"},
    "000688.SH": {"code": "588000.SH", "name": "科创50ETF", "match": "exact", "note": "精确跟踪科创50"},
    "000001.SH": {"code": "510210.SH", "name": "上证指数ETF", "match": "exact", "note": "精确跟踪上证综指"},
    # 31 个申万一级行业（按行业名称映射，近似行业 ETF）
    "银行": {"code": "512800.SH", "name": "银行ETF", "match": "proxy", "note": "近似跟踪中证银行"},
    "非银金融": {"code": "512000.SH", "name": "券商ETF", "match": "proxy", "note": "近似跟踪证券公司（不含保险）"},
    "房地产": {"code": "512200.SH", "name": "房地产ETF", "match": "proxy", "note": "近似跟踪中证全指房地产"},
    "电子": {"code": "515260.SH", "name": "电子ETF", "match": "proxy", "note": "近似跟踪中证电子50（也可看512480半导体）"},
    "计算机": {"code": "512720.SH", "name": "计算机ETF", "match": "proxy", "note": "近似跟踪中证计算机"},
    "通信": {"code": "515880.SH", "name": "通信ETF", "match": "proxy", "note": "近似跟踪中证全指通信设备"},
    "传媒": {"code": "512980.SH", "name": "传媒ETF", "match": "proxy", "note": "近似跟踪中证传媒"},
    "电力设备": {"code": "516160.SH", "name": "新能源ETF", "match": "proxy", "note": "近似跟踪中证新能源"},
    "国防军工": {"code": "512660.SH", "name": "军工ETF", "match": "proxy", "note": "近似跟踪中证军工"},
    "医药生物": {"code": "512010.SH", "name": "医药ETF", "match": "proxy", "note": "近似跟踪沪深300医药卫生"},
    "食品饮料": {"code": "515170.SH", "name": "食品饮料ETF", "match": "proxy", "note": "近似跟踪中证细分食品饮料"},
    "家用电器": {"code": "159996.SZ", "name": "家电ETF", "match": "proxy", "note": "近似跟踪中证全指家用电器"},
    "汽车": {"code": "516110.SH", "name": "汽车ETF", "match": "proxy", "note": "近似跟踪中证800汽车"},
    "机械设备": {"code": "516960.SH", "name": "机械ETF", "match": "proxy", "note": "近似跟踪中证细分机械设备"},
    "煤炭": {"code": "515220.SH", "name": "煤炭ETF", "match": "proxy", "note": "近似跟踪中证煤炭"},
    "钢铁": {"code": "515210.SH", "name": "钢铁ETF", "match": "proxy", "note": "近似跟踪中证钢铁"},
    "有色金属": {"code": "512400.SH", "name": "有色金属ETF", "match": "proxy", "note": "近似跟踪中证申万有色金属"},
    "基础化工": {"code": "159870.SZ", "name": "化工ETF", "match": "proxy", "note": "近似跟踪中证细分化工"},
    "石油石化": {"code": "561360.SH", "name": "石油ETF", "match": "proxy", "note": "近似跟踪中证油气产业"},
    "农林牧渔": {"code": "159825.SZ", "name": "农业ETF", "match": "proxy", "note": "近似跟踪中证农业主题"},
    "建筑材料": {"code": "159745.SZ", "name": "建材ETF", "match": "proxy", "note": "近似跟踪中证全指建筑材料"},
    "建筑装饰": {"code": "516970.SH", "name": "基建50ETF", "match": "proxy", "note": "近似跟踪中证基建"},
    "公用事业": {"code": "159611.SZ", "name": "电力ETF", "match": "proxy", "note": "近似跟踪中证全指电力公用事业"},
    "环保": {"code": "512580.SH", "name": "环保ETF", "match": "proxy", "note": "近似跟踪中证环保产业"},
    "交通运输": {"code": "159666.SZ", "name": "交运ETF", "match": "proxy", "note": "近似跟踪中证全指运输"},
    # 无主流高流动性纯行业 ETF 的板块
    "轻工制造": {"code": "", "name": "无主流纯行业ETF", "match": "none", "note": "建议参考中证500/消费宽基"},
    "纺织服饰": {"code": "", "name": "无主流纯行业ETF", "match": "none", "note": "建议参考消费宽基"},
    "商贸零售": {"code": "", "name": "无主流纯行业ETF", "match": "none", "note": "建议参考消费ETF(159928)"},
    "社会服务": {"code": "", "name": "无主流纯行业ETF", "match": "none", "note": "可参考旅游ETF(159766，口径偏窄)"},
    "美容护理": {"code": "", "name": "无主流纯行业ETF", "match": "none", "note": "暂无高流动性纯行业ETF"},
    "综合": {"code": "", "name": "无对应行业ETF", "match": "none", "note": "综合类成分杂，不建议用单一ETF"},
}


def get_etf_info(key: str) -> dict[str, str]:
    return ETF_MAP.get(
        key,
        {"code": "", "name": "无对应ETF", "match": "none", "note": "暂无主流高流动性ETF映射"},
    )
