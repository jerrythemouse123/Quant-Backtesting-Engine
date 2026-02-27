import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

class BacktestEngine:
    """
    量化回测引擎核心类
    用于接收带有交易信号的数据框，自动完成撮合、结算与绩效评估
    """
    
    # 1. 构造函数：这台机器在出厂时需要输入什么？
    def __init__(self, data, signal_col='signal_multi', initial_capital=100000, fee_rate=0.0005):
        # 内部留存一份数据的拷贝，防止污染原始数据
        self.data = data.copy()
        self.signal_col = signal_col
        self.initial_capital = initial_capital
        self.fee_rate = fee_rate
        
        # 预留一个变量，用于存储回测跑完后的结果
        self.results = None 

    # 2. 核心运行模块：结算账户净值
    def run(self):
        print("⚙️ 回测引擎启动，正在处理订单与结算...")
        df = self.data
        
        # 避免未来函数：信号推迟一天作为实际仓位
        df['position'] = df[self.signal_col].shift(1).fillna(0)
        
        # 计算基准收益 (每日真实涨跌幅)
        df['daily_return'] = df['close'].pct_change().fillna(0)
        
        # 计算策略毛收益
        df['strategy_return'] = df['position'] * df['daily_return']
        
        # 扣除交易摩擦成本
        df['trade_action'] = df['position'].diff().abs().fillna(0)
        df['strategy_return'] -= df['trade_action'] * self.fee_rate
        
        # 计算累计资金净值 (起始资金 * 累计收益率)
        df['cum_benchmark'] = self.initial_capital * (1 + df['daily_return']).cumprod()
        df['cum_strategy'] = self.initial_capital * (1 + df['strategy_return']).cumprod()
        
        self.results = df
        return self.results

    # 3. 绩效评估模块：计算核心风控指标
    def evaluate(self):
        if self.results is None:
            print("⚠️ 请先调用 run() 方法运行回测！")
            return
            
        df = self.results
        
        # 计算收益率
        total_benchmark_return = (df['cum_benchmark'].iloc[-1] / self.initial_capital - 1) * 100
        total_strategy_return = (df['cum_strategy'].iloc[-1] / self.initial_capital - 1) * 100
        
        # 计算夏普比率 (假设无风险利率 3%)
        daily_rf_rate = 0.03 / 252
        df['excess_return'] = df['strategy_return'] - daily_rf_rate
        annualized_sharpe = (df['excess_return'].mean() / df['excess_return'].std()) * np.sqrt(252)
        
        # 计算最大回撤
        df['high_watermark'] = df['cum_strategy'].cummax()
        df['drawdown'] = (df['cum_strategy'] - df['high_watermark']) / df['high_watermark']
        max_drawdown = df['drawdown'].min() * 100
        
        total_trades = df['trade_action'].sum() / 2
        
        print("\n" + "="*45)
        print("📊 量化策略绩效评估报告 (Engine Report)")
        print("="*45)
        print(f"初始资金:           ¥{self.initial_capital:,.2f}")
        print(f"策略最终净值:       ¥{df['cum_strategy'].iloc[-1]:,.2f}")
        print(f"基准累计收益:       {total_benchmark_return:.2f}%")
        print(f"策略累计收益:       {total_strategy_return:.2f}%")
        print(f"年化夏普比率:       {annualized_sharpe:.2f}")
        print(f"最大回撤:           {max_drawdown:.2f}%")
        print(f"总交易次数:         {total_trades:.0f} 次")
        print("="*45 + "\n")

    # 4. 可视化模块：一键生成标准图表
    def plot_results(self, title="Backtest Results"):
        if self.results is None:
            return
            
        df = self.results
        plt.figure(figsize=(12, 6))
        plt.plot(df.index, df['cum_benchmark'], label='Benchmark', color='gray', linestyle='--')
        plt.plot(df.index, df['cum_strategy'], label='Strategy Net Value', color='blue', linewidth=2)
        
        # 标记持仓区间
        plt.fill_between(df.index, df['cum_strategy'].min(), df['cum_strategy'].max(), 
                         where=df['position']==1, color='lightblue', alpha=0.3, label='Holding Period')

        plt.title(title, fontsize=14)
        plt.ylabel('Capital Balance (¥)')
        plt.legend(loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()









