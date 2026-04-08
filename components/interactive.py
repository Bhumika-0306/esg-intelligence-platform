"""
Interactive components and features for ESG Intelligence Platform
Peer comparison, export tools, and interactive filters
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from utils.constants import COLOR_SCHEME, STRATEGY_PALETTE


def peer_comparison_widget(ticker_input, esg_scores, ticker_summary, max_peers=5):
    """
    Display peer comparison widget showing sector competitors.
    
    Args:
        ticker_input (str): Reference ticker
        esg_scores (pd.DataFrame): ESG scores dataframe
        ticker_summary (pd.DataFrame): Ticker summary dataframe
        max_peers (int): Maximum number of peers to display
    
    Returns:
        pd.DataFrame: Peer comparison data
    """
    try:
        # Get ticker sector
        ticker_data = esg_scores[esg_scores["Ticker"] == ticker_input.upper()]
        if ticker_data.empty or "Sector" not in ticker_data.columns:
            st.warning("Unable to determine sector for peer comparison")
            return None
        
        sector = ticker_data["Sector"].values[0]
        
        # Get sector peers
        sector_peers = esg_scores[
            (esg_scores["Sector"] == sector) & 
            (esg_scores["Ticker"] != ticker_input.upper())
        ].copy()
        
        if sector_peers.empty:
            st.info("No peer companies found in sector")
            return None
        
        # Sort by ESG score and get top peers
        sector_peers = sector_peers.sort_values("ESG_Total").head(max_peers)
        
        # Display comparison
        st.markdown('<div class="section-header">Peer Comparison</div>', unsafe_allow_html=True)
        
        comparison_data = sector_peers[["Ticker", "ESG_Total", "Sentiment_Score"]].copy()
        comparison_data["ESG_Total"] = comparison_data["ESG_Total"].apply(lambda x: f"{x:.1f}")
        comparison_data["Sentiment_Score"] = comparison_data["Sentiment_Score"].apply(lambda x: f"{x:+.3f}")
        
        st.dataframe(comparison_data, use_container_width=True, height=200)
        
        return sector_peers
    except Exception as e:
        st.error(f"Peer comparison error: {str(e)[:100]}")
        return None


def export_data_widget(data_dict, ticker_input=""):
    """
    Display export buttons for data and charts.
    
    Args:
        data_dict (dict): Dictionary of data to export {name: dataframe}
        ticker_input (str): Optional ticker for filename
    """
    st.markdown('<div class="section-header">Export Options</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Download Data (CSV)", use_container_width=True):
            # Combine all dataframes
            export_df = pd.concat([df for df in data_dict.values()], keys=data_dict.keys())
            csv_data = export_df.to_csv(index=True)
            
            filename = f"esg_analysis_{ticker_input}_{pd.Timestamp.now().strftime('%Y%m%d')}.csv"
            st.download_button(
                label="Click to Download CSV",
                data=csv_data,
                file_name=filename,
                mime="text/csv"
            )
            st.success("CSV ready for download")
    
    with col2:
        if st.button("Export Summary", use_container_width=True):
            summary_text = f"ESG Intelligence Platform Export\n"
            summary_text += f"Ticker: {ticker_input}\n"
            summary_text += f"Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            
            for name, df in data_dict.items():
                summary_text += f"\n{name}:\n"
                summary_text += df.to_string()
            
            st.download_button(
                label="Click to Download Summary",
                data=summary_text,
                file_name=f"summary_{ticker_input}_{pd.Timestamp.now().strftime('%Y%m%d')}.txt",
                mime="text/plain"
            )


def filter_widget(data_df, key_suffix=""):
    """
    Create interactive filter widget for dataframe.
    
    Args:
        data_df (pd.DataFrame): Data to filter
        key_suffix (str): Unique key suffix for multiple filters
    
    Returns:
        pd.DataFrame: Filtered dataframe
    """
    with st.expander("Filters"):
        filtered_df = data_df.copy()
        
        # Column filter
        cols = st.multiselect(
            "Select Columns",
            options=data_df.columns.tolist(),
            default=data_df.columns.tolist(),
            key=f"col_filter_{key_suffix}"
        )
        
        if cols:
            filtered_df = filtered_df[cols]
        
        # Numeric range filters
        numeric_cols = filtered_df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols[:3]:  # Limit to first 3 numeric columns
            if col in filtered_df.columns:
                min_val, max_val = float(filtered_df[col].min()), float(filtered_df[col].max())
                range_val = st.slider(
                    f"Filter {col}",
                    min_value=min_val,
                    max_value=max_val,
                    value=(min_val, max_val),
                    key=f"range_{col}_{key_suffix}"
                )
                filtered_df = filtered_df[
                    (filtered_df[col] >= range_val[0]) & 
                    (filtered_df[col] <= range_val[1])
                ]
        
        return filtered_df
    
    return data_df


def correlation_heatmap(data_df, title="Correlation Matrix"):
    """
    Create correlation heatmap for numeric columns.
    
    Args:
        data_df (pd.DataFrame): Data to analyze
        title (str): Chart title
    """
    try:
        numeric_df = data_df.select_dtypes(include=[np.number])
        
        if numeric_df.empty or numeric_df.shape[1] < 2:
            st.warning("Insufficient numeric data for correlation analysis")
            return
        
        # Calculate correlation
        corr_matrix = numeric_df.corr()
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(corr_matrix, cmap="RdYlGn", aspect="auto", vmin=-1, vmax=1)
        
        # Set ticks and labels
        ax.set_xticks(np.arange(len(corr_matrix.columns)))
        ax.set_yticks(np.arange(len(corr_matrix.columns)))
        ax.set_xticklabels(corr_matrix.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(corr_matrix.columns, fontsize=8)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Correlation", rotation=270, labelpad=15)
        
        ax.set_title(title, fontsize=10, fontweight="bold")
        plt.tight_layout()
        
        st.pyplot(fig, use_container_width=True)
        plt.close()
    except Exception as e:
        st.error(f"Correlation heatmap error: {str(e)[:100]}")


def drawdown_analysis(returns_series):
    """
    Analyze and visualize drawdown periods.
    
    Args:
        returns_series (pd.Series): Return series
    """
    try:
        # Calculate cumulative returns
        cumulative = (1 + returns_series).cumprod()
        
        # Calculate running maximum
        running_max = cumulative.expanding().max()
        
        # Calculate drawdown
        drawdown = (cumulative - running_max) / running_max
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
        
        # Plot cumulative returns
        ax1.plot(cumulative.index, cumulative, color="#00d4a8", linewidth=1.5, label="Portfolio Value")
        ax1.fill_between(cumulative.index, cumulative, alpha=0.1, color="#00d4a8")
        ax1.set_ylabel("Cumulative Return")
        ax1.set_title("Portfolio Performance & Drawdown Analysis")
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Plot drawdown
        ax2.fill_between(drawdown.index, drawdown, 0, color="#e84855", alpha=0.6, label="Drawdown")
        ax2.set_ylabel("Drawdown (%)")
        ax2.set_xlabel("Date")
        ax2.axhline(0, color="#2e3440", linewidth=0.8)
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # Format y-axis as percentage
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y*100:.0f}%"))
        
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()
        
        # Display drawdown statistics
        max_dd = drawdown.min()
        max_dd_date = drawdown.idxmin()
        st.metric("Maximum Drawdown", f"{max_dd*100:.2f}%", delta=f"at {max_dd_date}")
        
    except Exception as e:
        st.error(f"Drawdown analysis error: {str(e)[:100]}")


def performance_heatmap(returns_df, title="Monthly Returns Heatmap"):
    """
    Create monthly performance heatmap.
    
    Args:
        returns_df (pd.DataFrame): Returns dataframe with date index
        title (str): Chart title
    """
    try:
        # Add month/year columns for heatmap
        if hasattr(returns_df.index, 'year'):
            returns_df_copy = returns_df.copy()
            returns_df_copy['year'] = returns_df_copy.index.year
            returns_df_copy['month'] = returns_df_copy.index.month
        else:
            st.warning("Unable to parse dates for heatmap")
            return
        
        # Pivot for heatmap
        pivot_data = returns_df_copy.pivot_table(
            values=returns_df.columns[0],
            index='month',
            columns='year',
            aggfunc='sum'
        )
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(10, 5))
        im = ax.imshow(pivot_data, cmap="RdYlGn", aspect="auto")
        
        # Labels
        ax.set_xticks(np.arange(len(pivot_data.columns)))
        ax.set_yticks(np.arange(len(pivot_data.index)))
        ax.set_xticklabels(pivot_data.columns, rotation=45)
        ax.set_yticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                            'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][:len(pivot_data)])
        
        # Add values to cells
        for i in range(len(pivot_data.index)):
            for j in range(len(pivot_data.columns)):
                val = pivot_data.iloc[i, j]
                if pd.notna(val):
                    ax.text(j, i, f"{val:.1f}%", ha="center", va="center", 
                           color="black" if abs(val) < 5 else "white", fontsize=8)
        
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Month")
        ax.set_xlabel("Year")
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Return (%)", rotation=270, labelpad=15)
        
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()
        
    except Exception as e:
        st.error(f"Performance heatmap error: {str(e)[:100]}")
