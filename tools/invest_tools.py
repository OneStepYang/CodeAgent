"""
投资分析工具模块

提供投资相关的可调用工具：
- 获取国际金价实时行情
- 获取原油价格实时行情
- 获取主要货币汇率
- 获取全球主要股指行情
- 获取美联储利率/货币政策新闻
- 获取国际科技与半导体行业新闻
- 获取加密货币行情
- 投资风险评估分析
- 财经新闻聚合
"""

import json
import re
import urllib.request
import urllib.error
from datetime import datetime, timezone, timedelta

from langchain_core.tools import tool
from pydantic import BaseModel, Field


# ========== 辅助函数 ==========

def _fetch_url(url: str, headers: dict = None, timeout: int = 15) -> str:
    """通用 URL 抓取函数"""
    default_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "application/json, text/html, */*",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }
    if headers:
        default_headers.update(headers)

    req = urllib.request.Request(url, headers=default_headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def _fetch_json(url: str, headers: dict = None, timeout: int = 15) -> dict:
    """抓取 JSON API"""
    text = _fetch_url(url, headers=headers, timeout=timeout)
    return json.loads(text)


def _extract_text_from_html(html: str, max_length: int = 5000) -> str:
    """从 HTML 中提取纯文本"""
    from html.parser import HTMLParser

    class TextExtractor(HTMLParser):
        def __init__(self):
            super().__init__()
            self.text_parts = []
            self.skip_tags = {"script", "style", "head", "meta", "link", "nav", "footer"}
            self._skip = False

        def handle_starttag(self, tag, attrs):
            if tag in self.skip_tags:
                self._skip = True

        def handle_endtag(self, tag):
            if tag in self.skip_tags:
                self._skip = False

        def handle_data(self, data):
            if not self._skip:
                stripped = data.strip()
                if stripped:
                    self.text_parts.append(stripped)

    parser = TextExtractor()
    parser.feed(html)
    text = "\n".join(parser.text_parts)
    text = re.sub(r'\n{3,}', '\n\n', text)

    if len(text) > max_length:
        text = text[:max_length] + f"\n\n... (内容已截断)"
    return text


# ========== 工具参数 Schema ==========

class GetGoldPriceSchema(BaseModel):
    """获取国际黄金价格"""
    pass


class GetOilPriceSchema(BaseModel):
    """获取国际原油价格"""
    pass


class GetStockIndexSchema(BaseModel):
    """获取全球主要股指行情"""
    pass


class GetCryptoPriceSchema(BaseModel):
    """获取加密货币价格"""
    symbol: str = Field(
        default="bitcoin",
        description="加密货币名称，支持: bitcoin, ethereum, solana, ripple, cardano, dogecoin 等"
    )


class GetExchangeRateSchema(BaseModel):
    """获取主要货币汇率"""
    base_currency: str = Field(
        default="USD",
        description="基准货币代码，如 USD, EUR, CNY, JPY, GBP 等"
    )


class GetFedNewsSchema(BaseModel):
    """获取美联储利率与货币政策相关新闻"""
    pass


class GetTechSemiconductorNewsSchema(BaseModel):
    """获取国际科技与半导体行业新闻动态"""
    pass


class GetFinancialNewsSchema(BaseModel):
    """获取综合财经新闻"""
    category: str = Field(
        default="business",
        description="新闻类别: business(商业), technology(科技), science(科学), health(健康)"
    )


class InvestmentRiskAnalysisSchema(BaseModel):
    """投资风险评估分析工具"""
    asset_type: str = Field(
        description="资产类型，如: 黄金, 原油, 美股, A股, 加密货币, 债券, 外汇"
    )
    investment_amount: float = Field(
        default=0,
        description="投资金额（可选），用于计算风险敞口"
    )
    risk_tolerance: str = Field(
        default="medium",
        description="风险承受能力: low(保守), medium(稳健), high(激进)"
    )


class GetCommodityPriceSchema(BaseModel):
    """获取大宗商品价格概览"""
    pass


# ========== 工具实现 ==========

@tool("get_gold_price", args_schema=GetGoldPriceSchema)
def get_gold_price() -> str:
    """
    获取国际黄金（XAU/USD）实时价格行情。
    返回当前金价、涨跌幅等关键信息。
    """
    try:
        # 使用免费 API 获取金价
        url = "https://api.metals.dev/v1/latest?api_key=demo&currency=USD&unit=toz"
        data = _fetch_json(url)

        if "metals" in data and "gold" in data["metals"]:
            gold_price = data["metals"]["gold"]
            silver_price = data["metals"].get("silver", "N/A")
            platinum_price = data["metals"].get("platinum", "N/A")

            result = f"📊 国际贵金属实时行情 (USD/盎司)\n"
            result += f"{'='*40}\n"
            result += f"🥇 黄金 (XAU): ${gold_price:.2f}\n"
            if silver_price != "N/A":
                result += f"🥈 白银 (XAG): ${silver_price:.2f}\n"
            if platinum_price != "N/A":
                result += f"💎 铂金 (XPT): ${platinum_price:.2f}\n"
            result += f"{'='*40}\n"
            result += f"数据来源: metals.dev | 更新时间: {data.get('timestamps', {}).get('metal', 'N/A')}"
            return result
        else:
            # 备用方案：从网页抓取
            return _fetch_gold_price_fallback()

    except Exception as e:
        return _fetch_gold_price_fallback()


def _fetch_gold_price_fallback() -> str:
    """金价备用获取方案"""
    try:
        url = "https://data-asg.goldprice.org/dbXRates/USD"
        data = _fetch_json(url)
        if "items" in data and len(data["items"]) > 0:
            item = data["items"][0]
            gold_price = item.get("xauPrice", 0)
            silver_price = item.get("xagPrice", 0)
            change = item.get("chgXau", 0)
            pct_change = item.get("pcXau", 0)

            result = f"📊 国际贵金属实时行情 (USD/盎司)\n"
            result += f"{'='*40}\n"
            result += f"🥇 黄金 (XAU): ${gold_price:.2f}\n"
            result += f"   涨跌: {'+' if change >= 0 else ''}{change:.2f} ({'+' if pct_change >= 0 else ''}{pct_change:.2f}%)\n"
            if silver_price:
                result += f"🥈 白银 (XAG): ${silver_price:.2f}\n"
            result += f"{'='*40}"
            return result
        return "⚠️ 暂时无法获取金价数据，请稍后重试"
    except Exception as e:
        return f"⚠️ 获取金价失败: {str(e)}。建议通过其他渠道查询最新金价。"


@tool("get_oil_price", args_schema=GetOilPriceSchema)
def get_oil_price() -> str:
    """
    获取国际原油（WTI/Brent）实时价格行情。
    返回布伦特原油和西德克萨斯中质原油价格。
    """
    try:
        # 使用 Yahoo Finance 的非官方 API
        symbols = ["CL=F", "BZ=F"]  # WTI, Brent
        results = []

        for symbol in symbols:
            try:
                url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1d&range=1d"
                data = _fetch_json(url)

                chart = data.get("chart", {}).get("result", [{}])[0]
                meta = chart.get("meta", {})

                price = meta.get("regularMarketPrice", 0)
                prev_close = meta.get("chartPreviousClose", 0)
                currency = meta.get("currency", "USD")

                if price and prev_close:
                    change = price - prev_close
                    pct_change = (change / prev_close) * 100

                    name = "WTI 原油" if symbol == "CL=F" else "布伦特原油"
                    results.append({
                        "name": name,
                        "price": price,
                        "change": change,
                        "pct_change": pct_change,
                        "currency": currency
                    })
            except Exception:
                continue

        if results:
            output = f"🛢️ 国际原油实时行情\n"
            output += f"{'='*45}\n"
            for r in results:
                arrow = "📈" if r["change"] >= 0 else "📉"
                sign = "+" if r["change"] >= 0 else ""
                output += f"{arrow} {r['name']}: ${r['price']:.2f}/{r['currency']}\n"
                output += f"   涨跌: {sign}{r['change']:.2f} ({sign}{r['pct_change']:.2f}%)\n"
            output += f"{'='*45}\n"
            output += f"数据来源: Yahoo Finance"
            return output
        else:
            return _fetch_oil_price_fallback()

    except Exception as e:
        return _fetch_oil_price_fallback()


def _fetch_oil_price_fallback() -> str:
    """原油价格备用获取方案"""
    try:
        html = _fetch_url("https://www.oil-price.net/")
        text = _extract_text_from_html(html, max_length=3000)

        # 尝试提取价格信息
        output = f"🛢️ 国际原油价格参考\n"
        output += f"{'='*45}\n"
        output += f"（以下为网页抓取参考数据）\n\n"

        # 查找包含价格的关键行
        lines = text.split('\n')
        price_lines = []
        for line in lines:
            if any(kw in line.lower() for kw in ['brent', 'wti', 'crude', 'oil price', '原油']):
                if '$' in line or 'USD' in line:
                    price_lines.append(line.strip())

        if price_lines:
            for pl in price_lines[:5]:
                output += f"  {pl}\n"
        else:
            output += f"  抓取内容: {text[:500]}\n"

        output += f"{'='*45}"
        return output
    except Exception as e:
        return f"⚠️ 获取原油价格失败: {str(e)}。建议通过其他渠道查询最新油价。"


@tool("get_stock_index", args_schema=GetStockIndexSchema)
def get_stock_index() -> str:
    """
    获取全球主要股票指数行情。
    包括：道琼斯、标普500、纳斯达克、上证指数、恒生指数、日经225等。
    """
    try:
        indices = {
            "^DJI": "道琼斯工业",
            "^GSPC": "标普500",
            "^IXIC": "纳斯达克",
            "000001.SS": "上证综指",
            "^HSI": "恒生指数",
            "^N225": "日经225",
            "^FTSE": "富时100",
        }

        results = []
        for symbol, name in indices.items():
            try:
                url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1d&range=1d"
                data = _fetch_json(url)

                chart = data.get("chart", {}).get("result", [{}])[0]
                meta = chart.get("meta", {})

                price = meta.get("regularMarketPrice", 0)
                prev_close = meta.get("chartPreviousClose", 0)

                if price and prev_close:
                    change = price - prev_close
                    pct_change = (change / prev_close) * 100
                    results.append({
                        "name": name,
                        "price": price,
                        "change": change,
                        "pct_change": pct_change
                    })
            except Exception:
                continue

        if results:
            output = f"📈 全球主要股指行情\n"
            output += f"{'='*55}\n"
            output += f"{'指数名称':<12} {'最新点位':>12} {'涨跌':>10} {'涨跌幅':>8}\n"
            output += f"{'-'*55}\n"
            for r in results:
                arrow = "🔴" if r["change"] < 0 else "🟢"
                sign = "+" if r["change"] >= 0 else ""
                output += f"{arrow} {r['name']:<10} {r['price']:>12,.2f} {sign}{r['change']:>9,.2f} {sign}{r['pct_change']:>6.2f}%\n"
            output += f"{'='*55}\n"
            output += f"数据来源: Yahoo Finance"
            return output
        else:
            return "⚠️ 暂时无法获取股指数据，请稍后重试"

    except Exception as e:
        return f"⚠️ 获取股指行情失败: {str(e)}"


@tool("get_crypto_price", args_schema=GetCryptoPriceSchema)
def get_crypto_price(symbol: str = "bitcoin") -> str:
    """
    获取加密货币实时价格。
    支持 Bitcoin、Ethereum、Solana 等主流加密货币。
    """
    try:
        # CoinGecko 免费 API
        url = f"https://api.coingecko.com/api/v3/simple/price?ids={symbol}&vs_currencies=usd&include_24hr_change=true&include_24hr_vol=true&include_market_cap=true"
        data = _fetch_json(url)

        if symbol.lower() in data:
            coin_data = data[symbol.lower()]
            price = coin_data.get("usd", 0)
            change_24h = coin_data.get("usd_24h_change", 0)
            volume_24h = coin_data.get("usd_24h_vol", 0)
            market_cap = coin_data.get("usd_market_cap", 0)

            arrow = "📈" if change_24h >= 0 else "📉"
            sign = "+" if change_24h >= 0 else ""

            output = f"🪙 加密货币行情 - {symbol.upper()}\n"
            output += f"{'='*45}\n"
            output += f"{arrow} 当前价格: ${price:,.2f}\n"
            output += f"   24h涨跌: {sign}{change_24h:.2f}%\n"
            output += f"   24h成交量: ${volume_24h:,.0f}\n"
            output += f"   市值: ${market_cap:,.0f}\n"
            output += f"{'='*45}\n"
            output += f"数据来源: CoinGecko"
            return output
        else:
            return f"⚠️ 未找到 '{symbol}' 的价格数据。支持的加密货币: bitcoin, ethereum, solana, ripple, cardano, dogecoin 等"

    except Exception as e:
        return f"⚠️ 获取加密货币价格失败: {str(e)}"


@tool("get_exchange_rate", args_schema=GetExchangeRateSchema)
def get_exchange_rate(base_currency: str = "USD") -> str:
    """
    获取主要货币汇率。
    默认以美元为基准，返回对人民币、欧元、日元、英镑等主要货币的汇率。
    """
    try:
        base_currency = base_currency.upper().strip()
        url = f"https://open.er-api.com/v6/latest/{base_currency}"
        data = _fetch_json(url)

        if data.get("result") == "success":
            rates = data.get("rates", {})
            target_currencies = ["CNY", "EUR", "GBP", "JPY", "HKD", "KRW", "AUD", "CAD", "CHF", "SGD", "TWD", "INR"]

            output = f"💱 汇率行情 (基准: 1 {base_currency})\n"
            output += f"{'='*45}\n"

            for currency in target_currencies:
                if currency in rates:
                    rate = rates[currency]
                    output += f"  {currency}: {rate:.4f}\n"

            output += f"{'='*45}\n"
            output += f"更新时间: {data.get('time_last_update_utc', 'N/A')}\n"
            output += f"数据来源: Open Exchange Rates"
            return output
        else:
            return f"⚠️ 无法获取 {base_currency} 的汇率数据"

    except Exception as e:
        return f"⚠️ 获取汇率失败: {str(e)}"


@tool("get_fed_news", args_schema=GetFedNewsSchema)
def get_fed_news() -> str:
    """
    获取美联储利率决议与货币政策相关的最新新闻动态。
    包括加息/降息预期、联邦基金利率、通胀数据等关键信息。
    """
    try:
        # 从多个来源获取美联储相关新闻
        results = []

        # 来源1: 抓取 Fed 官方信息
        try:
            url = "https://www.federalreserve.gov/newsevents.htm"
            html = _fetch_url(url)
            text = _extract_text_from_html(html, max_length=2000)
            if text:
                results.append(("美联储官网", text[:1500]))
        except Exception:
            pass

        # 来源2: 抓取财经新闻
        try:
            url = "https://finance.yahoo.com/topic/federal-reserve/"
            html = _fetch_url(url)
            text = _extract_text_from_html(html, max_length=3000)
            if text:
                # 提取标题类内容
                lines = [l.strip() for l in text.split('\n') if len(l.strip()) > 15]
                results.append(("Yahoo Finance", '\n'.join(lines[:15])))
        except Exception:
            pass

        # 来源3: 获取当前利率参考
        current_rate_info = _get_fed_rate_reference()

        output = f"🏛️ 美联储货币政策动态\n"
        output += f"{'='*50}\n\n"

        if current_rate_info:
            output += f"📌 当前利率参考:\n{current_rate_info}\n\n"

        if results:
            for source, content in results:
                output += f"📰 来源: {source}\n"
                output += f"{'-'*40}\n"
                output += f"{content}\n\n"
        else:
            output += "⚠️ 暂时无法抓取最新新闻，以下为参考信息:\n\n"
            output += _get_fed_analysis_framework()

        output += f"{'='*50}\n"
        output += f"💡 提示: 关注CPI、非农就业数据、FOMC会议纪要等关键指标"
        return output

    except Exception as e:
        return f"⚠️ 获取美联储新闻失败: {str(e)}\n\n{_get_fed_analysis_framework()}"


def _get_fed_rate_reference() -> str:
    """获取美联储利率参考信息"""
    try:
        url = "https://www.federalreserve.gov/monetarypolicy/openmarket.htm"
        html = _fetch_url(url, timeout=10)
        text = _extract_text_from_html(html, max_length=1000)
        lines = [l.strip() for l in text.split('\n') if 'rate' in l.lower() or 'percent' in l.lower() or '%' in l]
        if lines:
            return '\n'.join(lines[:5])
    except Exception:
        pass
    return "联邦基金利率目标区间请参考美联储官网: https://www.federalreserve.gov/"


def _get_fed_analysis_framework() -> str:
    """美联储政策分析框架"""
    return """
📋 美联储政策分析关键指标:
1. 联邦基金利率 - 当前目标区间
2. CPI/PCE 通胀数据 - 目标 2%
3. 非农就业数据 - 劳动力市场健康度
4. GDP 增长率 - 经济整体表现
5. FOMC 会议纪要 - 政策方向信号
6. 点阵图 - 未来利率路径预期

🔍 关注要点:
- 加息周期: 利空股市、利好美元、利空黄金
- 降息周期: 利好股市、利空美元、利好黄金
- 量化紧缩(QT): 收缩流动性
- 量化宽松(QE): 释放流动性
"""


@tool("get_tech_semiconductor_news", args_schema=GetTechSemiconductorNewsSchema)
def get_tech_semiconductor_news() -> str:
    """
    获取国际科技与半导体行业最新新闻动态。
    涵盖：芯片制造、AI发展、科技巨头动态、出口管制、供应链变化等。
    """
    try:
        results = []

        # 来源1: 抓取科技新闻
        try:
            url = "https://www.tomshardware.com/tech-industry"
            html = _fetch_url(url)
            text = _extract_text_from_html(html, max_length=3000)
            lines = [l.strip() for l in text.split('\n') if len(l.strip()) > 20]
            if lines:
                results.append(("Tom's Hardware", '\n'.join(lines[:12])))
        except Exception:
            pass

        # 来源2: 半导体行业
        try:
            url = "https://www.semiconductorengineering.com/"
            html = _fetch_url(url)
            text = _extract_text_from_html(html, max_length=3000)
            lines = [l.strip() for l in text.split('\n') if len(l.strip()) > 20]
            if lines:
                results.append(("Semiconductor Engineering", '\n'.join(lines[:12])))
        except Exception:
            pass

        # 来源3: Reuters 科技
        try:
            url = "https://www.reuters.com/technology/"
            html = _fetch_url(url)
            text = _extract_text_from_html(html, max_length=3000)
            lines = [l.strip() for l in text.split('\n') if len(l.strip()) > 20]
            if lines:
                results.append(("Reuters Technology", '\n'.join(lines[:12])))
        except Exception:
            pass

        output = f"🔬 国际科技与半导体行业动态\n"
        output += f"{'='*55}\n\n"

        if results:
            for source, content in results:
                output += f"📰 来源: {source}\n"
                output += f"{'-'*45}\n"
                output += f"{content}\n\n"
        else:
            output += "⚠️ 暂时无法抓取最新新闻，以下为行业关注要点:\n\n"
            output += _get_semiconductor_analysis()

        output += f"{'='*55}\n"
        output += f"💡 重点关注: TSMC/三星产能、AI芯片需求、出口管制政策、供应链转移趋势"
        return output

    except Exception as e:
        return f"⚠️ 获取科技半导体新闻失败: {str(e)}\n\n{_get_semiconductor_analysis()}"


def _get_semiconductor_analysis() -> str:
    """半导体行业分析要点"""
    return """
📋 半导体行业关键关注点:

🏭 制造端:
- TSMC (台积电): 先进制程进展、产能扩张
- Samsung: 3nm/2nm 制程竞争
- Intel: IDM 2.0 战略、代工业务

🤖 AI 芯片:
- NVIDIA: GPU 需求、数据中心业务
- AMD: MI300 系列竞争态势
- 自研芯片: Google TPU、Apple Silicon

🌐 地缘政治:
- 美国对华芯片出口管制
- 中国半导体自主化进程
- 日本/荷兰设备出口限制

📊 市场趋势:
- AI 驱动的芯片需求周期
- 存储芯片价格周期
- 汽车芯片供需平衡
"""


@tool("get_financial_news", args_schema=GetFinancialNewsSchema)
def get_financial_news(category: str = "business") -> str:
    """
    获取综合财经新闻。
    支持不同类别：商业、科技、科学、健康等。
    """
    try:
        valid_categories = ["business", "technology", "science", "health", "general"]
        if category not in valid_categories:
            category = "business"

        results = []

        # 来源1: BBC News
        try:
            url = f"https://feeds.bbci.co.uk/news/{category}/rss.xml"
            html = _fetch_url(url)
            # 简单提取 RSS 标题
            titles = re.findall(r'<title><!\[CDATA\[(.*?)\]\]></title>', html)
            if not titles:
                titles = re.findall(r'<title>(.*?)</title>', html)
            if titles:
                results.append(("BBC News", titles[1:11]))  # 跳过频道标题
        except Exception:
            pass

        # 来源2: Reuters
        try:
            url = "https://www.reuters.com/business/"
            html = _fetch_url(url)
            text = _extract_text_from_html(html, max_length=3000)
            lines = [l.strip() for l in text.split('\n') if len(l.strip()) > 25]
            if lines:
                results.append(("Reuters Business", lines[:10]))
        except Exception:
            pass

        output = f"📰 综合财经新闻 ({category})\n"
        output += f"{'='*55}\n\n"

        if results:
            for source, content in results:
                output += f"📌 来源: {source}\n"
                output += f"{'-'*45}\n"
                if isinstance(content, list):
                    for i, item in enumerate(content, 1):
                        output += f"  {i}. {item}\n"
                else:
                    output += f"{content}\n"
                output += "\n"
        else:
            output += "⚠️ 暂时无法获取最新新闻，请稍后重试"

        output += f"{'='*55}\n"
        output += f"⏰ 抓取时间: {datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')} (北京时间)"
        return output

    except Exception as e:
        return f"⚠️ 获取财经新闻失败: {str(e)}"


@tool("investment_risk_analysis", args_schema=InvestmentRiskAnalysisSchema)
def investment_risk_analysis(asset_type: str, investment_amount: float = 0, risk_tolerance: str = "medium") -> str:
    """
    投资风险评估分析工具。
    根据资产类型、投资金额和风险承受能力，提供风险分析和建议。
    """
    try:
        # 资产风险等级定义
        risk_profiles = {
            "黄金": {"risk_level": "中低", "volatility": "15-20%", "factors": ["美元走势", "地缘政治", "通胀预期", "央行购金"], "correlation": "与美元负相关，与通胀正相关"},
            "原油": {"risk_level": "高", "volatility": "30-50%", "factors": ["OPEC+产量", "地缘政治", "全球经济", "库存数据"], "correlation": "与经济增长正相关"},
            "美股": {"risk_level": "中高", "volatility": "15-25%", "factors": ["企业盈利", "美联储政策", "经济数据", "市场情绪"], "correlation": "与经济增长正相关"},
            "A股": {"risk_level": "高", "volatility": "20-35%", "factors": ["政策导向", "经济数据", "外资流向", "市场情绪"], "correlation": "受政策影响大"},
            "加密货币": {"risk_level": "极高", "volatility": "50-100%+", "factors": ["监管政策", "市场情绪", "技术发展", "机构参与"], "correlation": "与风险资产有一定相关性"},
            "债券": {"risk_level": "低", "volatility": "3-8%", "factors": ["利率走势", "信用评级", "通胀预期", "期限结构"], "correlation": "与股票负相关（通常）"},
            "外汇": {"risk_level": "中高", "volatility": "5-15%", "factors": ["利率差异", "经济数据", "政治事件", "央行政策"], "correlation": "因货币对而异"},
            "房地产": {"risk_level": "中", "volatility": "5-15%", "factors": ["利率环境", "人口趋势", "政策调控", "经济周期"], "correlation": "与利率负相关"},
        }

        # 风险承受能力建议
        tolerance_advice = {
            "low": "保守型：建议配置 70% 低风险资产（债券、货币基金）+ 30% 中风险资产",
            "medium": "稳健型：建议配置 40% 低风险 + 40% 中风险 + 20% 高风险资产",
            "high": "激进型：建议配置 20% 低风险 + 40% 中风险 + 40% 高风险资产",
        }

        # 查找资产类型（模糊匹配）
        matched_asset = None
        for key in risk_profiles:
            if key in asset_type or asset_type in key:
                matched_asset = key
                break

        if not matched_asset:
            available = "、".join(risk_profiles.keys())
            return f"⚠️ 未识别的资产类型 '{asset_type}'。\n支持的资产类型: {available}"

        profile = risk_profiles[matched_asset]

        output = f"📊 投资风险评估 - {matched_asset}\n"
        output += f"{'='*50}\n\n"

        output += f"🎯 资产风险画像:\n"
        output += f"  风险等级: {profile['risk_level']}\n"
        output += f"  年化波动率: {profile['volatility']}\n"
        output += f"  相关性: {profile['correlation']}\n\n"

        output += f"📌 关键影响因素:\n"
        for i, factor in enumerate(profile['factors'], 1):
            output += f"  {i}. {factor}\n"
        output += "\n"

        if investment_amount > 0:
            output += f"💰 投资金额分析:\n"
            output += f"  投资金额: ¥{investment_amount:,.2f}\n"
            # 简单风险敞口计算
            vol_range = profile['volatility'].replace('%', '').replace('+', '').split('-')
            if len(vol_range) == 2:
                try:
                    min_vol = float(vol_range[0]) / 100
                    max_vol = float(vol_range[1]) / 100
                    output += f"  潜在最大回撤: ¥{investment_amount * max_vol:,.2f} ({profile['volatility']})\n"
                    output += f"  建议止损位: ¥{investment_amount * 0.9:,.2f} (-10%)\n"
                except ValueError:
                    pass
            output += "\n"

        output += f"🛡️ 风险承受匹配 ({risk_tolerance}):\n"
        output += f"  {tolerance_advice.get(risk_tolerance, tolerance_advice['medium'])}\n\n"

        output += f"⚠️ 风险提示:\n"
        output += f"  1. 以上分析仅供参考，不构成投资建议\n"
        output += f"  2. 投资有风险，入市需谨慎\n"
        output += f"  3. 建议分散投资，控制单一资产仓位\n"
        output += f"  4. 定期审视投资组合，动态调整\n"
        output += f"{'='*50}"

        return output

    except Exception as e:
        return f"⚠️ 风险评估失败: {str(e)}"


@tool("get_commodity_price", args_schema=GetCommodityPriceSchema)
def get_commodity_price() -> str:
    """
    获取大宗商品价格概览。
    包括贵金属、能源、农产品等主要商品行情。
    """
    try:
        symbols = {
            "GC=F": "黄金",
            "SI=F": "白银",
            "CL=F": "WTI原油",
            "BZ=F": "布伦特原油",
            "NG=F": "天然气",
            "HG=F": "铜",
            "ZC=F": "玉米",
            "ZW=F": "小麦",
            "ZS=F": "大豆",
        }

        results = []
        for symbol, name in symbols.items():
            try:
                url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1d&range=1d"
                data = _fetch_json(url)

                chart = data.get("chart", {}).get("result", [{}])[0]
                meta = chart.get("meta", {})

                price = meta.get("regularMarketPrice", 0)
                prev_close = meta.get("chartPreviousClose", 0)

                if price and prev_close:
                    change = price - prev_close
                    pct_change = (change / prev_close) * 100
                    results.append({
                        "name": name,
                        "price": price,
                        "change": change,
                        "pct_change": pct_change
                    })
            except Exception:
                continue

        if results:
            output = f"📦 大宗商品价格概览\n"
            output += f"{'='*55}\n"
            output += f"{'商品名称':<10} {'最新价格':>12} {'涨跌':>10} {'涨跌幅':>8}\n"
            output += f"{'-'*55}\n"
            for r in results:
                arrow = "🔴" if r["change"] < 0 else "🟢"
                sign = "+" if r["change"] >= 0 else ""
                output += f"{arrow} {r['name']:<8} {r['price']:>12,.2f} {sign}{r['change']:>9,.2f} {sign}{r['pct_change']:>6.2f}%\n"
            output += f"{'='*55}\n"
            output += f"数据来源: Yahoo Finance"
            return output
        else:
            return "⚠️ 暂时无法获取大宗商品数据，请稍后重试"

    except Exception as e:
        return f"⚠️ 获取大宗商品价格失败: {str(e)}"


# 导出工具列表
invest_tools = [
    get_gold_price,
    get_oil_price,
    get_stock_index,
    get_crypto_price,
    get_exchange_rate,
    get_fed_news,
    get_tech_semiconductor_news,
    get_financial_news,
    investment_risk_analysis,
    get_commodity_price,
]
