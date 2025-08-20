import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output
import warnings
warnings.filterwarnings('ignore')

# Set style for seaborn plots
sns.set_style("whitegrid")
plt.style.use('seaborn-v0_8')

def load_and_validate_data(file_path):
    """
    Load and validate the Olympics data
    """
    print(f"Loading Olympics data from: {file_path}")
    try:
        df = pd.read_csv(file_path)
        print(f"Data loaded successfully! Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        
        # Standardize column names based on your actual data structure
        column_mapping = {}
        for col in df.columns:
            col_lower = col.lower().strip()
            if col_lower in ['country']:
                column_mapping[col] = 'Country'
            elif col_lower in ['years', 'year']:
                column_mapping[col] = 'Year'
            elif col_lower in ['sport']:
                column_mapping[col] = 'Sport'
            elif col_lower in ['medal']:
                column_mapping[col] = 'Medal'
            elif col_lower in ['athlete']:
                column_mapping[col] = 'Athlete'
            elif col_lower in ['gender']:
                column_mapping[col] = 'Gender'
            elif col_lower in ['event']:
                column_mapping[col] = 'Event'
            elif col_lower in ['discipline']:
                column_mapping[col] = 'Discipline'
            elif col_lower in ['noc']:
                column_mapping[col] = 'NOC'
        
        # Apply column mapping
        if column_mapping:
            df = df.rename(columns=column_mapping)
            print(f"✅ Standardized column names: {column_mapping}")
        
        # Display basic info
        print(f"\nDataset info:")
        print(df.info())
        
        # Create medal count columns from Medal column
        if 'Medal' in df.columns and not any(col in df.columns for col in ['Gold', 'Silver', 'Bronze']):
            print("✅ Creating medal count columns from Medal data...")
            df = create_medal_counts_from_data(df)
        
        print("\nFirst few rows:")
        print(df.head())
        
        return df
        
    except FileNotFoundError:
        print(f"❌ File not found: {file_path}")
        return None
    except Exception as e:
        print(f"❌ Error loading data: {str(e)}")
        return None

def create_medal_counts_from_data(df):
    """
    Create medal count columns from individual medal records
    """
    print("Creating aggregated medal counts...")
    
    # Group by Year, Country, Sport and count medals by type
    group_cols = ['Year', 'Country', 'Sport']
    medal_counts = df.groupby(group_cols + ['Medal']).size().unstack(fill_value=0)
    
    # Ensure we have Gold, Silver, Bronze columns
    for medal_type in ['Gold', 'Silver', 'Bronze']:
        if medal_type not in medal_counts.columns:
            medal_counts[medal_type] = 0
    
    # Calculate total
    medal_counts['Total'] = medal_counts[['Gold', 'Silver', 'Bronze']].sum(axis=1)
    
    # Reset index to make grouping columns regular columns again
    medal_counts = medal_counts.reset_index()
    
    print(f"✅ Medal counts created. Shape: {medal_counts.shape}")
    print("Sample of aggregated data:")
    print(medal_counts.head())
    
    return medal_counts

def create_seaborn_visualizations(df):
    """
    Create Seaborn visualizations
    """
    print("\n" + "="*50)
    print("CREATING SEABORN VISUALIZATIONS")
    print("="*50)
    
    # Visualization 1: Medal Distribution by Country (Top 10)
    if all(col in df.columns for col in ['Country', 'Gold', 'Silver', 'Bronze']):
        plt.figure(figsize=(14, 8))
        
        # Aggregate data by country
        country_medals = df.groupby('Country')[['Gold', 'Silver', 'Bronze']].sum().reset_index()
        country_medals['Total'] = country_medals['Gold'] + country_medals['Silver'] + country_medals['Bronze']
        country_medals = country_medals.sort_values('Total', ascending=False).head(10)
        
        # Melt the data for stacked bar plot
        medal_melted = country_medals.melt(id_vars=['Country'], 
                                         value_vars=['Gold', 'Silver', 'Bronze'],
                                         var_name='Medal_Type', value_name='Count')
        
        # Create stacked bar plot
        sns.barplot(data=medal_melted, x='Country', y='Count', hue='Medal_Type', 
                    palette=['#FFD700', '#C0C0C0', '#CD7F32'])
        plt.title('Top 10 Cities by Medal Count', fontsize=16, fontweight='bold')
        plt.xlabel('Country', fontsize=12)
        plt.ylabel('Number of Medals', fontsize=12)
        plt.xticks(rotation=45)
        plt.legend(title='Medal Type')
        plt.tight_layout()
        plt.show()
        print("✅ Created country medal distribution plot")
    else:
        print("❌ Could not create medal distribution plot - missing required columns")
    
    # Visualization 2: Medal Trends Over Years
    if 'Year' in df.columns and any(col in df.columns for col in ['Gold', 'Silver', 'Bronze']):
        plt.figure(figsize=(12, 6))
        
        # Aggregate medals by year
        yearly_medals = df.groupby('Year')[['Gold', 'Silver', 'Bronze']].sum().reset_index()
        
        # Create line plot
        plt.plot(yearly_medals['Year'], yearly_medals['Gold'], marker='o', linewidth=3, 
                 color='#FFD700', label='Gold', markersize=8)
        plt.plot(yearly_medals['Year'], yearly_medals['Silver'], marker='s', linewidth=3, 
                 color='#C0C0C0', label='Silver', markersize=8)
        plt.plot(yearly_medals['Year'], yearly_medals['Bronze'], marker='^', linewidth=3, 
                 color='#CD7F32', label='Bronze', markersize=8)
        
        plt.title('Medal Trends Over Olympic Years', fontsize=16, fontweight='bold')
        plt.xlabel('Year', fontsize=12)
        plt.ylabel('Number of Medals', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        print("✅ Created medal trends plot")
    else:
        print("❌ Could not create medal trends plot - missing required columns")
    
    # Visualization 3: Medal Distribution by Sport (Heatmap)
    if all(col in df.columns for col in ['Sport', 'Country', 'Total']):
        plt.figure(figsize=(14, 10))
        
        # Create pivot table for heatmap
        sport_country = df.groupby(['Sport', 'Country'])['Total'].sum().reset_index()
        pivot_table = sport_country.pivot(index='Sport', columns='Country', values='Total').fillna(0)
        
        # Select top sports and countries for better visualization
        top_sports = df.groupby('Sport')['Total'].sum().sort_values(ascending=False).head(10).index
        top_countries = df.groupby('Country')['Total'].sum().sort_values(ascending=False).head(10).index
        
        heatmap_data = pivot_table.loc[top_sports, top_countries]
        
        # Create heatmap
        sns.heatmap(heatmap_data, annot=True, cmap='YlOrRd', fmt='.0f', 
                   cbar_kws={'label': 'Total Medals'})
        plt.title('Medal Distribution by Sport and Cities (Top 10 Each)', fontsize=16, fontweight='bold')
        plt.xlabel('Country', fontsize=12)
        plt.ylabel('Sport', fontsize=12)
        plt.tight_layout()
        plt.show()
        print("✅ Created sport-country heatmap")
    else:
        print("❌ Could not create sport heatmap - missing required columns")

def create_dash_app(df):
    """
    Create and configure the Dash application
    """
    print("\n" + "="*50)
    print("CREATING INTERACTIVE PLOTLY DASHBOARD")
    print("="*50)
    
    # Initialize Dash app
    app = dash.Dash(__name__)
    
    # Get unique values for dropdowns
    years = sorted(df['Year'].unique()) if 'Year' in df.columns else []
    countries = sorted(df['Country'].unique()) if 'Country' in df.columns else []
    sports = sorted(df['Sport'].unique()) if 'Sport' in df.columns else []
    
    # Define the layout
    app.layout = html.Div([
        html.H1("🏅 Olympics Data Interactive Dashboard", 
                style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': '30px',
                       'fontFamily': 'Arial, sans-serif'}),
        
        # Controls Section
        html.Div([
            html.Div([
                html.Label("📅 Select Year(s):", style={'fontWeight': 'bold', 'marginBottom': '5px'}),
                dcc.Dropdown(
                    id='year-dropdown',
                    options=[{'label': year, 'value': year} for year in years],
                    value=years[-3:] if len(years) >= 3 else years,  # Last 3 years by default
                    multi=True,
                    style={'marginBottom': '20px'}
                ),
            ], style={'width': '48%', 'display': 'inline-block', 'marginRight': '4%'}),
            
            html.Div([
                html.Label("🌍 Select Countries:", style={'fontWeight': 'bold', 'marginBottom': '5px'}),
                dcc.Dropdown(
                    id='country-dropdown',
                    options=[{'label': country, 'value': country} for country in countries],
                    value=countries[:8] if len(countries) >= 8 else countries,  # Top 8 countries
                    multi=True,
                    style={'marginBottom': '20px'}
                ),
            ], style={'width': '48%', 'display': 'inline-block'}),
        ], style={'marginBottom': '30px'}),
        
        # Charts Row 1
        html.Div([
            html.Div([
                dcc.Graph(id='medal-bar-chart')
            ], style={'width': '48%', 'display': 'inline-block', 'marginRight': '4%'}),
            
            html.Div([
                dcc.Graph(id='medal-pie-chart')
            ], style={'width': '48%', 'display': 'inline-block'}),
        ], style={'marginBottom': '30px'}),
        
        # Charts Row 2
        html.Div([
            dcc.Graph(id='sport-performance')
        ], style={'marginBottom': '30px'}),
        
        html.Div([
            dcc.Graph(id='trend-analysis')
        ], style={'marginBottom': '30px'})
    ], style={'padding': '20px', 'fontFamily': 'Arial, sans-serif'})
    
    # Callbacks
    @app.callback(
        Output('medal-bar-chart', 'figure'),
        [Input('year-dropdown', 'value'),
         Input('country-dropdown', 'value')]
    )
    def update_bar_chart(selected_years, selected_countries):
        if not selected_years or not selected_countries:
            return {'data': [], 'layout': {'title': 'Please select years and countries'}}
        
        filtered_df = df[df['Year'].isin(selected_years) & df['Country'].isin(selected_countries)]
        
        if filtered_df.empty:
            return {'data': [], 'layout': {'title': 'No data available for selection'}}
        
        medal_summary = filtered_df.groupby('Country')[['Gold', 'Silver', 'Bronze']].sum().reset_index()
        
        fig = go.Figure()
        fig.add_trace(go.Bar(name='🥇 Gold', x=medal_summary['Country'], y=medal_summary['Gold'], 
                             marker_color='#FFD700'))
        fig.add_trace(go.Bar(name='🥈 Silver', x=medal_summary['Country'], y=medal_summary['Silver'], 
                             marker_color='#C0C0C0'))
        fig.add_trace(go.Bar(name='🥉 Bronze', x=medal_summary['Country'], y=medal_summary['Bronze'], 
                             marker_color='#CD7F32'))
        
        fig.update_layout(
            title='Medal Count by Country',
            barmode='stack',
            xaxis_title='Country',
            yaxis_title='Number of Medals'
        )
        return fig
    
    @app.callback(
        Output('medal-pie-chart', 'figure'),
        [Input('year-dropdown', 'value'),
         Input('country-dropdown', 'value')]
    )
    def update_pie_chart(selected_years, selected_countries):
        if not selected_years or not selected_countries:
            return {'data': [], 'layout': {'title': 'Please select years and countries'}}
        
        filtered_df = df[df['Year'].isin(selected_years) & df['Country'].isin(selected_countries)]
        
        if filtered_df.empty:
            return {'data': [], 'layout': {'title': 'No data available for selection'}}
        
        total_medals = filtered_df.groupby('Country')['Total'].sum().reset_index()
        
        fig = px.pie(total_medals, values='Total', names='Country', 
                     title='Medal Share by Country')
        fig.update_traces(textposition='inside', textinfo='percent+label')
        return fig
    
    @app.callback(
        Output('sport-performance', 'figure'),
        [Input('year-dropdown', 'value'),
         Input('country-dropdown', 'value')]
    )
    def update_sport_chart(selected_years, selected_countries):
        if not selected_years or not selected_countries:
            return {'data': [], 'layout': {'title': 'Please select years and countries'}}
        
        filtered_df = df[df['Year'].isin(selected_years) & df['Country'].isin(selected_countries)]
        
        if filtered_df.empty:
            return {'data': [], 'layout': {'title': 'No data available for selection'}}
        
        sport_medals = filtered_df.groupby('Sport')['Total'].sum().sort_values(ascending=True).tail(15)
        
        fig = px.bar(x=sport_medals.values, y=sport_medals.index, orientation='h',
                     title='Top 15 Sports by Medal Count',
                     labels={'x': 'Total Medals', 'y': 'Sport'})
        fig.update_layout(height=600)
        return fig
    
    @app.callback(
        Output('trend-analysis', 'figure'),
        [Input('country-dropdown', 'value')]
    )
    def update_trend_chart(selected_countries):
        if not selected_countries:
            return {'data': [], 'layout': {'title': 'Please select countries'}}
        
        filtered_df = df[df['Country'].isin(selected_countries)]
        
        if filtered_df.empty:
            return {'data': [], 'layout': {'title': 'No data available for selection'}}
        
        trend_data = filtered_df.groupby(['Year', 'Country'])['Total'].sum().reset_index()
        
        fig = px.line(trend_data, x='Year', y='Total', color='Country',
                      title='Medal Trends Over Years by Country',
                      markers=True)
        fig.update_layout(
            xaxis_title='Year',
            yaxis_title='Total Medals'
        )
        return fig
    
    return app

# Main execution
if __name__ == '__main__':
    # Try to load cleaned data first, then original data
    data_files = [
        r'c:\Users\pc\Desktop\oympics\olympics_cleaned.csv',
        r'c:\Users\pc\Desktop\oympics\olympics_sample.csv',
        r'c:\Users\pc\Desktop\oympics\olympics.csv'
    ]
    
    df = None
    for file_path in data_files:
        df = load_and_validate_data(file_path)
        if df is not None:
            break
    
    if df is None:
        print("❌ Could not load any data file. Please run the data cleaning script first.")
        exit(1)
    
    # Ensure we have necessary columns for medal counts
    if 'Total' not in df.columns and all(col in df.columns for col in ['Gold', 'Silver', 'Bronze']):
        df['Total'] = df['Gold'] + df['Silver'] + df['Bronze']
        print("✅ Created Total column")
    elif 'Medal' in df.columns and 'Total' not in df.columns:
        print("✅ Data contains individual medal records - aggregation already handled")
    
    # Create visualizations
    create_seaborn_visualizations(df)
    
    # Create and run dashboard
    app = create_dash_app(df)
    
    print("\n" + "="*60)
    print("🎉 SETUP COMPLETE!")
    print("="*60)
    print("✅ Data loaded and validated")
    print("✅ Seaborn visualizations created")
    print("✅ Interactive Plotly dashboard ready")
    
    print(f"\n📊 Dataset Summary:")
    print(f"   • Shape: {df.shape}")
    print(f"   • Years: {df['Year'].min()} - {df['Year'].max()}" if 'Year' in df.columns else "   • Years: Not available")
    print(f"   • Countries: {df['Country'].nunique()}" if 'Country' in df.columns else "   • Countries: Not available")
    print(f"   • Sports: {df['Sport'].nunique()}" if 'Sport' in df.columns else "   • Sports: Not available")
    
    print(f"\n🚀 To run the dashboard:")
    print("   Uncomment the last line and run: python your_script_name.py")
    print("   Then open: http://127.0.0.1:8050/")
    
    # Uncomment the line below to run the dashboard
    app.run(debug=True)