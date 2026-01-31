import streamlit as st
import streamlit.components.v1 as components
import ccxt
import pandas as pd
import pandas_ta as ta
import plotly.graph_objects as go
from openai import OpenAI
import httpx
import json
import os
import time
import re
import sqlite3
import math
import functools
from datetime import datetime, timedelta
from dotenv import load_dotenv

# --- 0. 加载环境配置 ---
load_dotenv()

# --- 1. 数据库模块 (完整保留) ---
class TradeDatabase:
    def __init__(self, db_name="live_trades.db"):
        self.conn = sqlite3.connect(db_name, check_same_thread=False)
        self.create_tables()

    def create_tables(self):
        cursor = self.conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS trade_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                symbol TEXT,
                action TEXT,
                order_type TEXT,
                leverage INTEGER,
                price REAL,
                quantity REAL,
                sl_price REAL,
                tp_price REAL,
                reason TEXT,
                thought TEXT,
                raw_response TEXT
            )
        ''')
        self.conn.commit()

    def log_trade(self, symbol, action, order_type, leverage, price, quantity, sl, tp, reason, thought, raw_response):
        cursor = self.conn.cursor()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            cursor.execute('''
                INSERT INTO trade_logs (timestamp, symbol, action, order_type, leverage, price, quantity, sl_price, tp_price, reason, thought, raw_response)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (timestamp, symbol, action, order_type, leverage, price, quantity, sl, tp, reason, thought, raw_response))
            self.conn.commit()
        except Exception as e:
            print(f"Log Error: {e}")
        return timestamp

    def get_logs(self):
        return pd.read_sql_query("SELECT * FROM trade_logs ORDER BY id DESC", self.conn)

# --- 2. 辅助模块 ---
def retry(max_retries=3, delay=2):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for i in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if i == max_retries - 1: print(f"Error: {e}")
                    time.sleep(delay)
            return None
        return wrapper
    return decorator

# --- 3. 核心实盘交易类 (融合小数下单逻辑) ---
class Live_Trader:
    def __init__(self):
        self.symbol = "BTC/USDT:USDT" # 既然支持0.01张，BTC也能玩！
        self.timeframe_main = "1h"
        self.timeframe_trend = "4h"
        
        self.db = TradeDatabase()
        
        api_key = os.getenv("DEEPSEEK_API_KEY")
        base_url = "https://api.deepseek.com"
        
        if not api_key:
            st.error("❌ 未找到 DEEPSEEK_API_KEY，请检查 .env 文件")
            st.stop()
            
        self.llm_client = OpenAI(
            api_key=api_key, 
            base_url=base_url,
            http_client=httpx.Client(proxy=os.getenv("PROXY_URL")) if os.getenv("PROXY_URL") else None
        )
        
        try:
            exchange_config = {
                'apiKey': os.getenv("OKX_API_KEY"),
                'secret': os.getenv("OKX_SECRET"),
                'password': os.getenv("OKX_PASSPHRASE"),
                'enableRateLimit': True,
                'timeout': 30000,
                'options': {'defaultType': 'swap'},
            }
            if os.getenv("PROXY_URL"):
                exchange_config['proxies'] = {'http': os.getenv("PROXY_URL"), 'https': os.getenv("PROXY_URL")}

            self.exchange = ccxt.okx(exchange_config)
            self.exchange.load_markets()
        except Exception as e:
            st.error(f"🔴 交易所连接失败: {e}")
            st.stop()

    def set_symbol(self, new_symbol):
        self.symbol = new_symbol
        self.exchange.load_markets()

    # [关键修改] 获取账户详情、持仓以及合约精度
    def get_account_status(self):
        try:
            bal = self.exchange.fetch_balance({'type': 'swap'})
            usdt_free = float(bal['free'].get('USDT', 0))
            usdt_total = float(bal['total'].get('USDT', 0))
            
            positions = self.exchange.fetch_positions(symbols=[self.symbol])
            pos_amt = 0.0
            pos_side = "NONE"
            entry_price = 0.0
            
            if positions:
                for pos in positions:
                    qty = float(pos['contracts'])
                    if qty > 0:
                        pos_amt = qty
                        pos_side = pos['side'].upper()
                        entry_price = float(pos['entryPrice'] or 0)
            
            # 获取合约精度 (最小购买单位)
            market = self.exchange.market(self.symbol)
            min_amount = market.get('limits', {}).get('amount', {}).get('min', 0.01) # 默认0.01
            if self.symbol.startswith("BTC"): min_amount = 0.01 # 强制修正BTC精度
            
            contract_size = float(market['contractSize'])
            ticker = self.exchange.fetch_ticker(self.symbol)
            current_price = ticker['last']
            
            # 1张合约的面值
            face_value = current_price * contract_size
            
            return usdt_free, usdt_total, pos_amt, pos_side, entry_price, min_amount, face_value
        except Exception as e:
            print(f"Account Error: {e}")
            return 0, 0, 0, "ERROR", 0, 1, 0

    # [关键新增] 计算最大可买张数 (支持小数)
    def calculate_max_quantity(self, usdt_balance, leverage, face_value, min_step):
        try:
            total_buying_power = usdt_balance * leverage
            raw_qty = total_buying_power / face_value
            # 向下取整到最小步长 (e.g. 0.056 -> 0.05)
            qty = math.floor(raw_qty / min_step) * min_step
            qty = float(f"{qty:.10g}") # 消除浮点误差
            return max(0.0, qty)
        except:
            return 0.0

    @retry(max_retries=3)
    def fetch_data(self, timeframe, limit=100):
        ohlcv = self.exchange.fetch_ohlcv(self.symbol, timeframe=timeframe, limit=limit)
        df = pd.DataFrame(ohlcv, columns=['ts', 'open', 'high', 'low', 'close', 'vol'])
        df['ts'] = pd.to_datetime(df['ts'], unit='ms')
        return df

    def process_indicators(self, df):
        if df.empty: return df
        df = df.copy()
        df.ta.sma(length=50, append=True)
        df.ta.ema(length=200, append=True)
        df.ta.rsi(length=14, append=True)
        df.ta.macd(append=True)
        df.ta.atr(length=14, append=True)
        df.ta.bbands(length=20, std=2, append=True)
        return df

    def get_market_analysis(self, limit=500): 
        df_1h = self.process_indicators(self.fetch_data(self.timeframe_main, limit=limit))
        df_4h = self.process_indicators(self.fetch_data(self.timeframe_trend, limit=limit))
        return df_1h, df_4h

    def ask_ai_decision(self, df_1h, df_4h, current_pos_amt, current_pos_side, usdt_free, face_value):
        latest_1h = df_1h.iloc[-1]
        latest_4h = df_4h.iloc[-1]
        
        pos_info = "无持仓"
        if current_pos_amt > 0:
            pos_info = f"持仓 {current_pos_amt} 张 ({current_pos_side})"

        market_summary = f"""
        【资金与门槛】
        可用余额: {usdt_free:.2f} USDT
        1张合约面值: {face_value:.2f} USDT (支持买0.01张)
        
        【市场快照】
        交易对: {self.symbol} | 现价: {latest_1h['close']:.2f}
        持仓状态: {pos_info}
        
        【技术指标】
        1H RSI: {latest_1h.get('RSI_14', 50):.1f} | ATR: {latest_1h.get('ATRr_14', 0):.2f}
        1H 布林带: 上={latest_1h.get('BBU_20_2.0', 0):.2f}, 下={latest_1h.get('BBL_20_2.0', 0):.2f}
        4H 趋势(EMA200): {latest_4h.get('EMA_200', 0):.2f}
        """
        
        system_prompt = """
        你是 DeepTrader Pro (4U战神版)。
        1. 资金管理：用户资金很少，你需要计算合理的杠杆（建议 10x-50x），确保能买入至少 0.01 张。
        2. 决策输出：OPEN_LONG, OPEN_SHORT, HOLD。
        
        必须返回纯 JSON 格式：
        {
            "analysis_thought": "资金较少，但趋势看涨...",
            "decision": "OPEN_SHORT",
            "order_type": "MARKET",
            "suggested_leverage": 20,
            "suggested_sl": 0,
            "suggested_tp": 0,
            "reason": "阻力位做空",
            "confidence": 80
        }
        """
        try:
            response = self.llm_client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": market_summary}],
                temperature=0.1
            )
            content = response.choices[0].message.content
            return self._parse_json(content), content
        except Exception as e:
            st.error(f"LLM 思考失败: {e}")
            return {"decision": "HOLD", "reason": f"AI Error: {e}"}, ""

    def _parse_json(self, text):
        try:
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if match: return json.loads(match.group(0))
            return {}
        except: return {}

    # [关键修改] 执行交易：接收小数数量，并进行余额检查
    def execute_real_order(self, action, current_price, leverage, sl, tp):
        msg = []
        try:
            # 1. 获取最新数据
            usdt_free, _, _, _, _, min_step, face_value = self.get_account_status()
            
            # 2. 计算数量 (使用95%资金梭哈)
            # 计算最大可买张数 (支持小数)
            quantity = self.calculate_max_quantity(usdt_free * 0.95, leverage, face_value, min_step)
            
            if quantity < min_step:
                return f"❌ 资金不足！{leverage}倍杠杆下只能买 {quantity} 张，小于最小限制 {min_step} 张。", False, 0

            # 3. 执行
            side = None
            if "LONG" in action: side = 'buy'
            if "SHORT" in action: side = 'sell'
            if not side: return "⚠️ 未知方向", False, 0

            try:
                self.exchange.set_leverage(leverage, self.symbol, params={'mgnMode': 'cross'})
                msg.append(f"⚙️ 杠杆: {leverage}x")
            except Exception as e:
                pass 

            # 下单
            order = self.exchange.create_order(self.symbol, 'market', side, quantity)
            exec_price = float(order.get('average') or order.get('price') or current_price)
            msg.append(f"🚀 成交: {side} {quantity}张 @ {exec_price}")

            # 挂止损止盈
            if sl > 0:
                close_side = 'sell' if side == 'buy' else 'buy'
                try:
                    params = {'stopLossPrice': sl, 'reduceOnly': True}
                    self.exchange.create_order(self.symbol, 'market', close_side, quantity, params=params)
                    msg.append(f"🛡️ SL @ {sl}")
                except: pass
            
            if tp > 0:
                close_side = 'sell' if side == 'buy' else 'buy'
                try:
                    self.exchange.create_order(self.symbol, 'limit', close_side, quantity, tp, params={'reduceOnly': True})
                    msg.append(f"💰 TP @ {tp}")
                except: pass

            return "\n".join(msg), True, quantity

        except Exception as e:
            return f"❌ 交易异常: {e}", False, 0

# --- 5. Streamlit 主逻辑 ---
st.set_page_config(page_title="DeepTrader Pro Max", layout="wide", page_icon="⚡")

if 'trader' not in st.session_state:
    st.session_state.trader = Live_Trader()
if 'last_run_time' not in st.session_state:
    st.session_state.last_run_time = None
if 'auto_active' not in st.session_state:
    st.session_state.auto_active = False
if 'latest_analysis' not in st.session_state:
    st.session_state.latest_analysis = None

trader = st.session_state.trader

# --- 侧边栏 ---
with st.sidebar:
    st.title("⚡ Pro Max (4U战神版)")
    
    # 币种选择
    target_coins = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "DOGE/USDT:USDT", "PEPE/USDT:USDT"]
    new_symbol = st.selectbox("选择标的", target_coins)
    if new_symbol != trader.symbol:
        trader.set_symbol(new_symbol)
        st.success(f"已切换至 {new_symbol}")
    
    st.divider()
    
    # 账户详情 (带小数位显示)
    try:
        usdt_free, usdt_total, pos_amt, pos_side, avg_price, min_step, face_val = trader.get_account_status()
        st.metric("可用资金", f"{usdt_free:.2f} U")
        st.caption(f"1张合约面值 ≈ {face_val:.1f} U | 最小可买 {min_step} 张")
        
        # 实时购买力检测
        can_buy = trader.calculate_max_quantity(usdt_free * 0.95, 10, face_val, min_step)
        if can_buy > 0:
            st.success(f"✅ 10x杠杆可买: {can_buy} 张")
        else:
            st.error("❌ 10x杠杆余额不足")

        if pos_amt > 0:
            color = "green" if pos_side == "LONG" else "red"
            st.markdown(f"**持仓**: :{color}[{pos_side}] {pos_amt}张 @ {avg_price}")
        else:
            st.caption("当前无持仓")
            
    except Exception as e:
        st.error(f"账户信息获取失败: {e}")

    # 自动刷新
    st.divider()
    auto_enabled = st.checkbox("✅ 启用 10分钟自动循环", value=st.session_state.auto_active)
    st.session_state.auto_active = auto_enabled

# --- [核心逻辑] 计算与执行 (Session State模式) ---
def run_analysis_and_trade(auto_mode=False):
    status_msg = st.empty()
    if auto_mode: status_msg.info("🤖 自动交易正在运行分析...")
    
    try:
        # 1. 获取数据
        df_1h, df_4h = trader.get_market_analysis(limit=500)
        usdt_free, _, pos_amt, pos_side, _, min_step, face_value = trader.get_account_status()
        current_price = df_1h.iloc[-1]['close']
        
        # 2. AI 思考 (传入资金和面值信息)
        res, raw_txt = trader.ask_ai_decision(df_1h, df_4h, pos_amt, pos_side, usdt_free, face_value)
        
        # 3. 解析结果
        action = res.get('decision', 'HOLD')
        leverage = res.get('suggested_leverage', 10)
        sl = res.get('suggested_sl', 0)
        tp = res.get('suggested_tp', 0)
        reason = res.get('reason', '')
        thought = res.get('analysis_thought', 'No thought content')
        
        # 4. 交易执行逻辑
        trade_log = ""
        trade_success = False
        exec_qty = 0
        
        if "OPEN" in action:
            if auto_mode:
                if pos_amt > 0:
                    trade_log = f"🛡️ 已有持仓 ({pos_side})，系统拦截自动开单。"
                else:
                    # 自动梭哈
                    msg, success, q = trader.execute_real_order(action, current_price, leverage, sl, tp)
                    exec_qty = q
                    if success:
                        trader.db.log_trade(trader.symbol, action, "MARKET", leverage, current_price, exec_qty, sl, tp, reason, thought, raw_txt)
                        trade_log = f"✅ 自动交易成功: {msg}"
                        trade_success = True
                    else:
                        trade_log = f"❌ 自动交易失败: {msg}"
            else:
                trade_log = "💡 手动模式：请点击下方按钮执行交易。"

        # 5. 存入 Session State
        st.session_state.latest_analysis = {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "thought": thought,
            "decision": action,
            "confidence": res.get('confidence', 0),
            "leverage": leverage,
            "sl": sl,
            "tp": tp,
            "reason": reason,
            "trade_log": trade_log,
            "raw_res": res
        }

        if auto_mode:
            st.session_state.last_run_time = datetime.now()
            status_msg.empty()

    except Exception as e:
        status_msg.error(f"分析出错: {e}")

# --- [UI渲染] 显示结果 ---
def render_last_analysis():
    if not st.session_state.latest_analysis:
        st.info("👋 尚未进行分析，请点击右侧按钮或等待自动运行。")
        return

    data = st.session_state.latest_analysis
    
    st.markdown(f"### 🧠 AI 思考矩阵 (更新于 {data['timestamp']})")
    
    with st.expander("查看 AI 完整思维链", expanded=True):
        st.write(data['thought'])
    
    c1, c2, c3 = st.columns(3)
    c1.metric("AI 决策", data['decision'], delta=f"信心: {data['confidence']}%")
    c2.metric("建议杠杆", f"{data['leverage']}x")
    c3.metric("止损/止盈", f"{data['sl']} / {data['tp']}")
    
    if data['decision'] == "HOLD":
        st.warning(f"🛑 AI 建议观望: {data['reason']}")
    elif "OPEN" in data['decision']:
        st.success(f"🚀 AI 建议开单: {data['reason']}")

    # 显示日志
    if data['trade_log']:
        if "成功" in data['trade_log']:
            st.success(data['trade_log'])
        elif "失败" in data['trade_log']:
            st.error(data['trade_log'])
        else:
            st.info(data['trade_log'])

# --- 辅助：定时 JS ---
def schedule_rerun(ms: int):
    try: ms = int(ms)
    except: ms = 5000
    ms = max(1000, min(ms, 60000))
    components.html(
        f"""<script>
        setTimeout(function() {{
            window.parent.location.reload();
        }}, {ms});
        </script>""",
        height=0,
    )

# --- 侧边栏自动逻辑 ---
if st.session_state.auto_active:
    with st.sidebar:
        if st.session_state.last_run_time is None:
            st.info("🚀 首次启动，正在执行分析...")
            run_analysis_and_trade(auto_mode=True)
            st.rerun() 
        else:
            next_run = st.session_state.last_run_time + timedelta(minutes=10)
            now = datetime.now()
            
            if now >= next_run:
                st.info("⏰ 定时已到，开始执行...")
                run_analysis_and_trade(auto_mode=True)
                st.rerun()
            else:
                st.caption(f"下次运行: {next_run.strftime('%H:%M:%S')}")
                seconds_left = int((next_run - now).total_seconds())
                st.info(f"⏳ 倒计时: {seconds_left}秒")

                if seconds_left <= 60:
                    schedule_rerun(1000)   
                elif seconds_left <= 300:
                    schedule_rerun(5000)   
                else:
                    schedule_rerun(15000)  
else:
    st.session_state.last_run_time = None

# --- 主界面布局 ---
st.title(f"🚀 DeepTrader - {trader.symbol}")

col1, col2 = st.columns([3, 1])

with col1:
    df_1h, df_4h = trader.get_market_analysis(limit=200)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df_1h['ts'], open=df_1h['open'], high=df_1h['high'], low=df_1h['low'], close=df_1h['close'], name='Price'))
    if 'BBU_20_2.0' in df_1h.columns:
         fig.add_trace(go.Scatter(x=df_1h['ts'], y=df_1h['BBU_20_2.0'], line=dict(color='gray', width=1), name='Upper'))
         fig.add_trace(go.Scatter(x=df_1h['ts'], y=df_1h['BBL_20_2.0'], line=dict(color='gray', width=1), name='Lower'))
    fig.update_layout(height=500, margin=dict(t=0,b=0,l=0,r=0), template="plotly_dark")
    st.plotly_chart(fig, width="stretch")

with col2:
    st.subheader("🤖 核心指令")
    
    # 手动分析
    if st.button("🧠 立即分析 (计算)", type="primary"):
        with st.spinner("AI 正在计算..."):
            run_analysis_and_trade(auto_mode=False)
        st.rerun()
    
    # 手动下单按钮 (从 Session State 获取建议)
    if st.session_state.latest_analysis and "OPEN" in st.session_state.latest_analysis['decision']:
        data = st.session_state.latest_analysis
        st.divider()
        st.caption("手动执行建议：")
        if st.button(f"🚀 确认执行 {data['decision']}?", type="secondary"):
             # 这里再次获取最新价格进行下单
            with st.spinner("正在提交订单..."):
                usdt_free, _, _, _, _, min_step, face_val = trader.get_account_status()
                # 重新计算最新价格
                df_now, _ = trader.get_market_analysis(limit=5)
                cur_price = df_now.iloc[-1]['close']
                
                msg, success, qty = trader.execute_real_order(data['decision'], cur_price, data['leverage'], data['sl'], data['tp'])
                if success:
                    st.success(msg)
                    trader.db.log_trade(trader.symbol, data['decision'], "MANUAL", data['leverage'], cur_price, qty, data['sl'], data['tp'], "Manual Confirm", data['thought'], "")
                else:
                    st.error(msg)

st.divider()
# 始终渲染最后一次分析结果
render_last_analysis()

st.subheader("📜 交易日志")
st.dataframe(trader.db.get_logs(), width="stretch")