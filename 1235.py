import baostock as bs
import pandas as pd
from datetime import datetime, timedelta

def fetch_stock_data(stock_code, days=365):
    """
    使用 Baostock 获取指定股票的历史日线数据并转化为 DataFrame
    """
    print(f"正在连接 Baostock 服务器...")
    # 1. 登录系统 (Baostock 必须先登录，虽然是免费匿名登录)
    lg = bs.login()
    if lg.error_code != '0':
        print(f"登录失败: {lg.error_msg}")
        return None
    print("登录成功！")

    # 2. 设定时间范围 (过去一年)
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
    print(f"准备拉取 {stock_code} 从 {start_date} 到 {end_date} 的数据...")

    # 3. 获取历史 K 线数据
    # 注意：adjustflag="3" 代表后复权。在做量化回测时，必须使用复权数据，否则分红派息会导致价格出现巨大的虚假跳空缺口。
    rs = bs.query_history_k_data_plus(
        stock_code,
        "date,code,open,high,low,close,volume,amount,pctChg", # 需要获取的字段: 日期, 代码, 开高低收, 成交量, 成交额, 涨跌幅
        start_date=start_date,
        end_date=end_date,
        frequency="d",     # "d" 代表日线
        adjustflag="3"     # "3" 代表后复权，"2" 代表前复权，"1" 代表不复权
    )
    
    if rs.error_code != '0':
        print(f"获取数据失败: {rs.error_msg}")
        bs.logout()
        return None

    # 4. 自动转化为 Pandas DataFrame
    # 较新版本的 baostock 直接提供了 get_data() 方法，非常便捷
    df = rs.get_data() 

    # 5. 登出系统 (释放服务器资源是一个好习惯)
    bs.logout()
    print("数据获取完毕，已断开连接。\n")

    # 6. 【关键步骤】数据清洗与类型转换
    # Baostock 默认返回的所有数据类型都是字符串 (String)，这无法进行数学计算。
    # 我们需要将其转换为浮点数 (Float)，并将日期设为时间索引 (DatetimeIndex)。
    if not df.empty:
        numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'amount', 'pctChg']
        df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric) # 转换为数值型
        df['date'] = pd.to_datetime(df['date'])                  # 转换为日期型
        df.set_index('date', inplace=True)                       # 将日期设置为索引，方便后续的时间序列分析
        
    return df

# === 执行主程序 ===
if __name__ == '__main__':
    # 贵州茅台的 Baostock 股票代码格式为 "sh.600519"
    moutai_code = "sh.600519"
    
    # 调用函数
    df_moutai = fetch_stock_data(moutai_code)
    
    # 打印结果查看
    if df_moutai is not None:
        print("--- 贵州茅台 (sh.600519) 过去一年日线数据前5行 ---")
        print(df_moutai.head())
        print("\n--- 数据字段类型检查 (确保都是 float64) ---")
        print(df_moutai.info())
        

import matplotlib.pyplot as plt

# 假设刚才获取并清洗好的数据框叫做 df_moutai
if df_moutai is not None and not df_moutai.empty:
    print("\n--- 开始计算移动平均线 (MA) ---")
    
    # 1. 计算 MA5 (5日均线，代表短期趋势)
    # 逻辑：取 'close' (收盘价) 这一列，按 5 天为一个窗口向下滑动，计算平均值
    df_moutai['MA5'] = df_moutai['close'].rolling(window=5).mean()
    
    # 2. 计算 MA20 (20日均线，通常代表月线，中短期趋势)
    df_moutai['MA20'] = df_moutai['close'].rolling(window=20).mean()
    
    # 3. 查看计算结果 (只看最近 10 天的数据，以防刷屏)
    # 你会发现前几天的 MA 数据是 NaN (空值)，因为天数不够计算出一个完整的窗口
    print(df_moutai[['close', 'MA5', 'MA20']].tail(10))

    print("\n--- 正在生成策略指标可视化图表 ---")
    
    # 4. 数据可视化 (强烈建议画图，这是量化回测中最直观的反馈)
    # 为了图表清晰，我们只截取最近 100 个交易日的数据来画图
    df_plot = df_moutai.tail(100)
    
    plt.figure(figsize=(12, 6)) # 设置画布大小
    
    # 绘制 K线的收盘价
    plt.plot(df_plot.index, df_plot['close'], label='Close Price', color='black', linewidth=1.5)
    
    # 绘制 MA5 和 MA20
    plt.plot(df_plot.index, df_plot['MA5'], label='MA5 (Short-term)', color='orange', linestyle='--')
    plt.plot(df_plot.index, df_plot['MA20'], label='MA20 (Mid-term)', color='blue', linestyle='-.')
    
    # 图表装饰
    plt.title('Kweichow Moutai (sh.600519) - Moving Average Crossover', fontsize=14)
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend() # 显示图例
    plt.grid(True, alpha=0.3) # 添加网格线
    
    # 旋转X轴日期标签，防止重叠
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # 显示图表
    plt.show()
    

import numpy as np
import matplotlib.pyplot as plt

# 假设 df_moutai 是之前包含 'close', 'MA5', 'MA20' 的 DataFrame
if df_moutai is not None and not df_moutai.empty:
    print("\n--- 开始进行向量化历史回测 ---")
    
    # 1. 数据清洗：去掉前期因为天数不够而无法计算出 MA20 的空值行 (NaN)
    df_backtest = df_moutai.dropna().copy()

    # 2. 生成交易信号 (Signal)
    # 逻辑：当 MA5 > MA20 时，产生做多信号记为 1；否则记为 0 (空仓)
    df_backtest['signal'] = np.where(df_backtest['MA5'] > df_backtest['MA20'], 1, 0)

    # 3. 【核心踩坑点】计算实际持仓 (Position) —— 避免未来函数
    # 在现实交易中，你今天收盘时看到了金叉(信号=1)，只能在明天开盘或收盘买入。
    # 如果用今天的信号乘以今天的收益率，就等于你穿越回早上买入，这是严重的“未来函数”。
    # 解决方法：将信号数据整体向后移动一天 (shift(1))，作为明天的实际持仓仓位。
    df_backtest['position'] = df_backtest['signal'].shift(1)
    df_backtest.fillna(0, inplace=True) # 第一天没有前一天的仓位，设为0

    # 4. 计算每日基准收益率 (Benchmark Return)
    # 即单纯计算茅台每天真实的涨跌幅 (今天收盘价 / 昨天收盘价 - 1)
    df_backtest['daily_return'] = df_backtest['close'].pct_change()
    df_backtest.fillna(0, inplace=True)

    # 5. 计算策略每日收益率 (Strategy Return)
    # 公式：策略收益 = 昨天的仓位状态 * 今天的真实涨跌幅
    df_backtest['strategy_return'] = df_backtest['position'] * df_backtest['daily_return']

    # 6. 【进阶实战】扣除交易手续费 (Friction Costs)
    # A股买卖有佣金和印花税。我们假设每次换仓（从0变1，或从1变0）产生万分之五的单边手续费。
    fee_rate = 0.0005
    # 计算仓位变化，如果不等于0，说明发生了买入或卖出动作
    df_backtest['trade_action'] = df_backtest['position'].diff().abs() 
    df_backtest.fillna(0, inplace=True)
    # 扣除对应天的手续费
    df_backtest['strategy_return'] = df_backtest['strategy_return'] - (df_backtest['trade_action'] * fee_rate)

    # 7. 计算累计净值 (Cumulative Returns)
    # 将每天的收益率累乘，模拟资金的复利增长过程。假设初始资金净值为 1。
    df_backtest['cum_benchmark'] = (1 + df_backtest['daily_return']).cumprod()
    df_backtest['cum_strategy'] = (1 + df_backtest['strategy_return']).cumprod()

    print("\n--- 回测结果摘要 ---")
    # 将最后的净值减 1 并乘以 100，转为百分比收益
    total_benchmark_return = (df_backtest['cum_benchmark'].iloc[-1] - 1) * 100
    total_strategy_return = (df_backtest['cum_strategy'].iloc[-1] - 1) * 100
    print(f"基准收益 (无脑一直持有茅台): {total_benchmark_return:.2f}%")
    print(f"策略收益 (双均线金叉死叉策略): {total_strategy_return:.2f}%")

    print("\n--- 正在生成收益率曲线对比图 ---")
    
    # 8. 绘制资金净值曲线
    plt.figure(figsize=(12, 6))
    plt.plot(df_backtest.index, df_backtest['cum_benchmark'], label='Benchmark (Buy & Hold)', color='gray', linestyle='--')
    plt.plot(df_backtest.index, df_backtest['cum_strategy'], label='MA Crossover Strategy', color='red', linewidth=2)
    
    # 用浅绿色标记出策略满仓（持有）的时间段
    plt.fill_between(df_backtest.index, 0.8, 1.2, where=df_backtest['position']==1, 
                     color='lightgreen', alpha=0.3, label='Holding Period (Position=1)', transform=plt.gca().get_xaxis_transform())

    plt.title('Backtest Results: MA Crossover vs Buy & Hold', fontsize=14)
    plt.xlabel('Date')
    plt.ylabel('Cumulative Return (1 = Initial Capital)')
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


import numpy as np

# 确保 df_backtest 已经计算出了 'strategy_return' 和 'cum_strategy'
if 'strategy_return' in df_backtest.columns and 'cum_strategy' in df_backtest.columns:
    print("\n--- 开始计算核心风控指标 ---")
    
    # 假设无风险年化收益率为 3% (例如参考十年期国债收益率)
    annual_rf_rate = 0.03
    # A股一年大约有 252 个交易日，计算每日无风险收益率
    daily_rf_rate = annual_rf_rate / 252

    # ---------------------------------------------------
    # 1. 计算夏普比率 (Sharpe Ratio)
    # ---------------------------------------------------
    # 第一步：计算策略的每日超额收益率 (Excess Return)
    df_backtest['excess_return'] = df_backtest['strategy_return'] - daily_rf_rate

    # 第二步：计算夏普比率。公式：超额收益率的均值 / 超额收益率的标准差
    # 注意：计算出的是“日度夏普”，必须乘以根号下252进行年化 (Annualization)
    daily_sharpe = df_backtest['excess_return'].mean() / df_backtest['excess_return'].std()
    annualized_sharpe = daily_sharpe * np.sqrt(252)

    # ---------------------------------------------------
    # 2. 计算最大回撤 (Maximum Drawdown)
    # ---------------------------------------------------
    # 第一步：计算每一天之前的历史最高资金净值 (High Watermark / 高水位线)
    # cummax() 会返回序列到当前位置的最大值
    df_backtest['high_watermark'] = df_backtest['cum_strategy'].cummax()

    # 第二步：计算每一天的回撤幅度。公式：(当日净值 - 历史最高水位) / 历史最高水位
    df_backtest['drawdown'] = (df_backtest['cum_strategy'] - df_backtest['high_watermark']) / df_backtest['high_watermark']

    # 第三步：找出整个回测期内的最大回撤 (最小值，因为回撤是负数)
    max_drawdown = df_backtest['drawdown'].min()

    print("\n--- 策略绩效评估 (Performance Metrics) ---")
    print(f"年化夏普比率 (Annualized Sharpe Ratio): {annualized_sharpe:.2f}")
    print(f"最大回撤 (Maximum Drawdown): {max_drawdown * 100:.2f}%")
    
    
    
    
import numpy as np

# 确保我们使用的是原始的、没有被 MA 策略污染过信号的清洗数据
# 我们重新从 df_moutai 复制一份干净的数据进行 MACD 回测
if df_moutai is not None and not df_moutai.empty:
    print("\n--- 开始计算 MACD 因子与生成交易信号 ---")
    df_macd = df_moutai.copy()

    # 1. 计算短期 (12日) 和长期 (26日) 的指数移动平均线 (EMA)
    # Pandas 的 ewm (Exponential Weighted functions) 方法专门用于计算指数加权
    # adjust=False 确保计算方式与经典金融软件（如同花顺、Wind）完全一致
    df_macd['EMA12'] = df_macd['close'].ewm(span=12, adjust=False).mean()
    df_macd['EMA26'] = df_macd['close'].ewm(span=26, adjust=False).mean()

    # 2. 计算差离值 DIF (快线)
    df_macd['DIF'] = df_macd['EMA12'] - df_macd['EMA26']

    # 3. 计算信号线 DEA (慢线，即 DIF 的 9日 EMA)
    df_macd['DEA'] = df_macd['DIF'].ewm(span=9, adjust=False).mean()

    # 4. 计算 MACD 柱状图 (Histogram)
    # 乘以 2 是为了放大视觉效果，这是行业惯例
    df_macd['MACD_Hist'] = 2 * (df_macd['DIF'] - df_macd['DEA'])

    # 5. 生成 MACD 交易信号 (金叉/死叉)
    # 逻辑：当快线 DIF 向上突破慢线 DEA 时，产生做多信号 (1)，否则空仓 (0)
    df_macd['signal'] = np.where(df_macd['DIF'] > df_macd['DEA'], 1, 0)

    # 6. 避免未来函数：信号向后推迟一天作为实际仓位
    df_macd['position'] = df_macd['signal'].shift(1)
    df_macd.fillna(0, inplace=True)

    print(df_macd[['close', 'DIF', 'DEA', 'MACD_Hist', 'position']].tail(10))
    print("\nMACD 因子计算完毕，信号已生成！")
    



import numpy as np

if 'DIF' in df_macd.columns:
    print("\n--- 开始计算 RSI 因子并构建双重共振策略 ---")
    
    # ---------------------------------------------------
    # 1. 计算 RSI 因子 (标准 14 日周期)
    # ---------------------------------------------------
    window = 14
    # 计算每日价格变动 (今天收盘价 - 昨天收盘价)
    delta = df_macd['close'].diff()
    
    # 分离上涨幅度和下跌幅度
    # clip(lower=0) 会把所有负数变成 0，保留正数 (上涨)
    gain = delta.clip(lower=0) 
    # clip(upper=0) 会把所有正数变成 0，保留负数并取绝对值 (下跌)
    loss = -1 * delta.clip(upper=0) 
    
    # 使用指数移动平均 (EMA) 计算平均上涨和下跌幅度
    # 这里的 com=window-1 是为了拟合 RSI 发明者 Wilder 的平滑算法
    avg_gain = gain.ewm(com=window-1, adjust=False).mean()
    avg_loss = loss.ewm(com=window-1, adjust=False).mean()
    
    # 计算 RS (相对强度) 和 RSI
    rs = avg_gain / avg_loss
    df_macd['RSI_14'] = 100 - (100 / (1 + rs))
    
    # ---------------------------------------------------
    # 2. 构建“双重共振”交易信号
    # ---------------------------------------------------
    # 逻辑设定：
    # 条件 A (趋势确认): MACD 快线大于慢线 (DIF > DEA)，处于多头区间
    # 条件 B (动量确认): RSI 大于 50，说明多方力量占据主导
    # 只有当 A 和 B 同时满足时 (&)，才发出做多信号 (1)，否则空仓 (0)
    
    condition_macd_bull = df_macd['DIF'] > df_macd['DEA']
    condition_rsi_strong = df_macd['RSI_14'] > 50
    
    df_macd['signal_multi'] = np.where(condition_macd_bull & condition_rsi_strong, 1, 0)
    
    # 3. 避免未来函数：信号向后推迟一天作为明天的实际仓位
    df_macd['position_multi'] = df_macd['signal_multi'].shift(1)
    df_macd.fillna(0, inplace=True) # 填补 NaN

    # 打印结果检查
    print("\n--- 最新双因子信号数据 (前5行) ---")
    print(df_macd[['close', 'DIF', 'DEA', 'RSI_14', 'signal_multi', 'position_multi']].tail(10))
    print("\n✅ MACD与RSI双重共振信号已生成！")




import matplotlib.pyplot as plt
import numpy as np

if 'position_multi' in df_macd.columns:
    print("\n--- 开始回测 MACD + RSI 双重共振策略 ---")

    # 1. 基础数据准备 (重用之前算好的 daily_return)
    df_macd['daily_return'] = df_macd['close'].pct_change()
    df_macd.fillna(0, inplace=True)

    # 2. 计算策略收益 (严格扣除摩擦成本)
    df_macd['strategy_return'] = df_macd['position_multi'] * df_macd['daily_return']
    
    fee_rate = 0.0005 # 万分之五单边手续费
    df_macd['trade_action'] = df_macd['position_multi'].diff().abs()
    df_macd.fillna(0, inplace=True)
    df_macd['strategy_return'] = df_macd['strategy_return'] - (df_macd['trade_action'] * fee_rate)

    # 3. 计算累计净值
    df_macd['cum_benchmark'] = (1 + df_macd['daily_return']).cumprod()
    df_macd['cum_strategy'] = (1 + df_macd['strategy_return']).cumprod()

    # 4. 计算风控指标 (夏普比率与最大回撤)
    annual_rf_rate = 0.03
    daily_rf_rate = annual_rf_rate / 252
    
    # 夏普比率
    df_macd['excess_return'] = df_macd['strategy_return'] - daily_rf_rate
    daily_sharpe = df_macd['excess_return'].mean() / df_macd['excess_return'].std()
    annualized_sharpe = daily_sharpe * np.sqrt(252)

    # 最大回撤
    df_macd['high_watermark'] = df_macd['cum_strategy'].cummax()
    df_macd['drawdown'] = (df_macd['cum_strategy'] - df_macd['high_watermark']) / df_macd['high_watermark']
    max_drawdown = df_macd['drawdown'].min()

    # 计算总交易次数 (买入算0.5次，卖出算0.5次，加起来除以2就是完整交易笔数)
    total_trades = df_macd['trade_action'].sum() / 2

    # 5. 打印对比结果
    total_benchmark_return = (df_macd['cum_benchmark'].iloc[-1] - 1) * 100
    total_strategy_return = (df_macd['cum_strategy'].iloc[-1] - 1) * 100
    
    print("\n===========================================")
    print("      多因子策略绩效评估 (MACD + RSI)      ")
    print("===========================================")
    print(f"基准累计收益 (无脑持有): {total_benchmark_return:.2f}%")
    print(f"策略累计收益:           {total_strategy_return:.2f}%")
    print(f"年化夏普比率:           {annualized_sharpe:.2f}")
    print(f"最大回撤:               {max_drawdown * 100:.2f}%")
    print(f"策略总换手次数:         {total_trades:.0f} 次")
    print("===========================================\n")

    # 6. 生成高级可视化图表
    plt.figure(figsize=(12, 6))
    plt.plot(df_macd.index, df_macd['cum_benchmark'], label='Benchmark (Buy & Hold)', color='gray', linestyle='--')
    plt.plot(df_macd.index, df_macd['cum_strategy'], label='MACD + RSI Strategy', color='purple', linewidth=2)
    
    # 用浅紫色标记出多因子策略满仓的时间段
    plt.fill_between(df_macd.index, 0.8, 1.2, where=df_macd['position_multi']==1, 
                     color='thistle', alpha=0.5, label='Holding Period (Multi-Factor)', transform=plt.gca().get_xaxis_transform())

    plt.title('Multi-Factor Strategy (MACD+RSI) Backtest Results', fontsize=14)
    plt.xlabel('Date')
    plt.ylabel('Cumulative Return (1 = Initial Capital)')
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()





from engine import BacktestEngine



import pandas as pd
import numpy as np
from engine import BacktestEngine

# 假设 df_moutai 已经通过 Baostock 获取完毕，并包含过去较长一段时间的历史数据
if df_moutai is not None and len(df_moutai) > 100:
    print("\n🔪 开始进行数据切割：样本内(In-Sample)与样本外(Out-of-Sample)测试...")

    # 1. 按 7:3 比例切割时间序列数据
    # 注意：金融数据必须按时间顺序切割，绝对不能随机打乱抽样！
    split_point = int(len(df_moutai) * 0.7)
    df_train = df_moutai.iloc[:split_point].copy()  # 样本内数据（前 70%）
    df_test = df_moutai.iloc[split_point:].copy()   # 样本外数据（后 30%）

    print(f"训练集 (样本内): {df_train.index[0].date()} 至 {df_train.index[-1].date()} (共 {len(df_train)} 天)")
    print(f"测试集 (样本外): {df_test.index[0].date()} 至 {df_test.index[-1].date()} (共 {len(df_test)} 天)")

    # ==========================================
    # 阶段一：在样本内（训练集）进行网格搜索寻找最优参数
    # ==========================================
    print("\n🔍 阶段一：在训练集中寻找最优均线参数...")
    short_windows = range(5, 21, 5)
    long_windows = range(20, 61, 5)
    
    best_sharpe = -999 # 初始化一个极小的夏普比率
    best_params = (None, None)

    for short_window in short_windows:
        for long_window in long_windows:
            if short_window >= long_window:
                continue
            
            df_temp = df_train.copy()
            # 计算当前参数下的均线和信号
            df_temp['MA_short'] = df_temp['close'].rolling(window=short_window).mean()
            df_temp['MA_long'] = df_temp['close'].rolling(window=long_window).mean()
            df_temp['signal'] = np.where(df_temp['MA_short'] > df_temp['MA_long'], 1, 0)
            
            # 喂给引擎跑回测
            engine_train = BacktestEngine(data=df_temp, signal_col='signal', initial_capital=100000)
            df_res = engine_train.run()
            
            # 计算夏普比率 (用于选拔最优参数)
            daily_rf_rate = 0.03 / 252
            excess_return = df_res['strategy_return'] - daily_rf_rate
            sharpe = (excess_return.mean() / excess_return.std()) * np.sqrt(252)
            
            # 如果当前参数的夏普更好，就记录下来
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_params = (short_window, long_window)

    print(f"🏆 训练集跑出的最优参数：短期均线 {best_params[0]}，长期均线 {best_params[1]}")
    print(f"📈 样本内 (In-Sample) 夏普比率：{best_sharpe:.2f}")

    # ==========================================
    # 阶段二：使用最优参数在样本外（测试集）进行盲测
    # ==========================================
    print("\n⚔️ 阶段二：锁定参数，进入测试集进行样本外盲测 (Out-of-Sample)...")
    
    df_oos = df_test.copy()
    
    # 核心：严格使用阶段一找到的 best_params，不能做任何微调
    df_oos['MA_short'] = df_oos['close'].rolling(window=best_params[0]).mean()
    df_oos['MA_long'] = df_oos['close'].rolling(window=best_params[1]).mean()
    df_oos['signal'] = np.where(df_oos['MA_short'] > df_oos['MA_long'], 1, 0)
    
    # 将盲测数据喂给引擎
    engine_test = BacktestEngine(data=df_oos, signal_col='signal', initial_capital=100000)
    engine_test.run()
    
    print("\n📊 样本外盲测绩效评估：")
    engine_test.evaluate()
    
    # 生成一张属于样本外测试的图表
    engine_test.plot_results(title=f"Out-of-Sample Test: MA({best_params[0]}, {best_params[1]})")

else:
    print("数据量太少，无法进行有意义的样本切割。请尝试获取至少过去 3 年的数据。")