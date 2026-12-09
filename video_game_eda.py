
from pathlib import Path
import warnings
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

#
DATA_URLS = [
    "https://raw.githubusercontent.com/CodingwithO/VideoGameSales/master/vgsales.csv",
    "https://raw.githubusercontent.com/GregorUT/vgsales/master/vgsales.csv",
]
ROOT = Path("video_game_eda_output")
DATA_DIR = ROOT / "data"
PLOTS_DIR = ROOT / "plots"
REPORT_DIR = ROOT / "reports"

for folder in (DATA_DIR, PLOTS_DIR, REPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

CSV_PATH = DATA_DIR / "vgsales.csv"

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.figsize": (12, 6),
    "figure.dpi": 120,
    "savefig.dpi": 160,
    "axes.titlesize": 15,
    "axes.labelsize": 11,
    "font.family": "DejaVu Sans",
})

def download_dataset():
    if CSV_PATH.exists() and CSV_PATH.stat().st_size > 0:
        print(f"[OK] Using existing dataset: {CSV_PATH}")
        return

    headers = {"User-Agent": "Mozilla/5.0"}
    last_error = None

    for url in DATA_URLS:
        try:
            print(f"[INFO] Downloading dataset from: {url}")
            response = requests.get(url, headers=headers, timeout=30)
            response.raise_for_status()

            if "text/html" in response.headers.get("Content-Type", "").lower():
                raise ValueError("The URL returned HTML instead of a CSV file.")

            CSV_PATH.write_bytes(response.content)
            pd.read_csv(CSV_PATH, nrows=5)
            print(f"[OK] Dataset downloaded: {CSV_PATH}")
            return
        except Exception as exc:
            last_error = exc
            if CSV_PATH.exists():
                CSV_PATH.unlink()

    raise RuntimeError(
        "Could not download the dataset. Check your internet connection "
        f"or place vgsales.csv manually in {DATA_DIR}."
    ) from last_error


def load_dataset():
    download_dataset()
    data = pd.read_csv(CSV_PATH)
    print(f"[OK] Dataset loaded: {data.shape[0]:,} rows, {data.shape[1]} columns")
    return data



def data_understanding(data):
    print("\n" + "=" * 70)
    print("2. DATA UNDERSTANDING")
    print("=" * 70)

    print("\nFirst five rows:")
    print(data.head().to_string(index=False))

    print("\nDataset shape:", data.shape)
    print("\nColumn names:", data.columns.tolist())

    print("\nDataFrame information:")
    data.info()

    print("\nDescriptive statistics:")
    data.describe(include="all").T.to_csv(REPORT_DIR / "descriptive_statistics.csv")
    print(data.describe(include="all").T.to_string())

    data.dtypes.astype(str).rename("Data_Type").to_csv(
        REPORT_DIR / "data_types.csv"
    )



def data_quality(data):
    print("\n" + "=" * 70)
    print("3. DATA QUALITY ASSESSMENT")
    print("=" * 70)

    missing = pd.DataFrame({
        "Missing_Values": data.isna().sum(),
        "Missing_Percentage": data.isna().mean().mul(100).round(2),
    }).sort_values("Missing_Percentage", ascending=False)

    print("\nMissing values:")
    print(missing.to_string())
    missing.to_csv(REPORT_DIR / "missing_values.csv")

    duplicate_count = int(data.duplicated().sum())
    print("\nDuplicate rows:", duplicate_count)

    sales_cols = ["NA_Sales", "EU_Sales", "JP_Sales",
                  "Other_Sales", "Global_Sales"]
    available_sales = [c for c in sales_cols if c in data.columns]

    negative_sales = (data[available_sales] < 0).sum()
    print("\nNegative sales values:")
    print(negative_sales.to_string())

    if "Year" in data.columns:
        invalid_years = data["Year"].notna() & (
            (data["Year"] < 1970) | (data["Year"] > 2025)
        )
        print("\nYears outside the expected 1970-2025 range:",
              int(invalid_years.sum()))

    cleaned = data.copy()
    cleaned = cleaned.drop_duplicates()

    if "Name" in cleaned.columns:
        cleaned["Name"] = cleaned["Name"].astype("string").str.strip()
    if "Genre" in cleaned.columns:
        cleaned["Genre"] = cleaned["Genre"].astype("string").str.strip()
    if "Platform" in cleaned.columns:
        cleaned["Platform"] = cleaned["Platform"].astype("string").str.strip()
    if "Publisher" in cleaned.columns:
        cleaned["Publisher"] = cleaned["Publisher"].astype("string").str.strip()

    cleaned.to_csv(DATA_DIR / "vgsales_cleaned.csv", index=False)
    print("\n[OK] Cleaned working copy saved. Missing values were preserved.")
    return cleaned



def save_plot(filename):
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, bbox_inches="tight")
    plt.close()


def univariate_analysis(data):
    print("\n" + "=" * 70)
    print("4. UNIVARIATE ANALYSIS")
    print("=" * 70)

    if "Genre" in data:
        counts = data["Genre"].value_counts().dropna()
        plt.figure(figsize=(12, 6))
        sns.barplot(x=counts.values, y=counts.index)
        plt.title("Number of Games by Genre")
        plt.xlabel("Number of Games")
        plt.ylabel("Genre")
        save_plot("01_games_by_genre.png")

    if "Global_Sales" in data:
        values = data["Global_Sales"].dropna()
        plt.figure(figsize=(12, 6))
        sns.histplot(values, bins=50, kde=True)
        plt.title("Distribution of Global Video Game Sales")
        plt.xlabel("Global Sales (Millions)")
        plt.ylabel("Frequency")
        save_plot("02_global_sales_distribution.png")

        plt.figure(figsize=(12, 4))
        sns.boxplot(x=values)
        plt.title("Global Sales - Outlier Overview")
        plt.xlabel("Global Sales (Millions)")
        save_plot("03_global_sales_boxplot.png")

    if {"Name", "Global_Sales"}.issubset(data.columns):
        top_games = data.nlargest(10, "Global_Sales")
        top_games[["Name", "Platform", "Year", "Global_Sales"]].to_csv(
            REPORT_DIR / "top_10_games.csv", index=False
        )
        plt.figure(figsize=(13, 7))
        sns.barplot(data=top_games, x="Global_Sales", y="Name")
        plt.title("Top 10 Best-Selling Video Games")
        plt.xlabel("Global Sales (Millions)")
        plt.ylabel("Game")
        save_plot("04_top_10_games.png")

    if "Platform" in data:
        counts = data["Platform"].value_counts().head(15)
        plt.figure(figsize=(12, 7))
        sns.barplot(x=counts.values, y=counts.index)
        plt.title("Top 15 Platforms by Number of Games")
        plt.xlabel("Number of Games")
        plt.ylabel("Platform")
        save_plot("05_top_platforms_by_game_count.png")



def bivariate_analysis(data):
    print("\n" + "=" * 70)
    print("5. BIVARIATE ANALYSIS")
    print("=" * 70)

    if {"Genre", "Global_Sales"}.issubset(data.columns):
        genre_sales = (
            data.groupby("Genre", dropna=True)["Global_Sales"]
            .agg(["sum", "mean", "count"])
            .sort_values("sum", ascending=False)
        )
        genre_sales.to_csv(REPORT_DIR / "genre_sales_analysis.csv")

        plt.figure(figsize=(12, 7))
        sns.barplot(x=genre_sales["sum"].values, y=genre_sales.index)
        plt.title("Total Global Sales by Genre")
        plt.xlabel("Total Global Sales (Millions)")
        plt.ylabel("Genre")
        save_plot("06_global_sales_by_genre.png")

    if {"Platform", "Global_Sales"}.issubset(data.columns):
        platform_sales = (
            data.groupby("Platform")["Global_Sales"]
            .sum().sort_values(ascending=False).head(15)
        )
        platform_sales.to_csv(REPORT_DIR / "platform_sales_analysis.csv")

        plt.figure(figsize=(12, 7))
        sns.barplot(x=platform_sales.values, y=platform_sales.index)
        plt.title("Top 15 Platforms by Global Sales")
        plt.xlabel("Total Global Sales (Millions)")
        plt.ylabel("Platform")
        save_plot("07_global_sales_by_platform.png")

    if {"Publisher", "Global_Sales"}.issubset(data.columns):
        publisher_sales = (
            data.groupby("Publisher")["Global_Sales"]
            .sum().sort_values(ascending=False).head(10)
        )
        publisher_sales.to_csv(REPORT_DIR / "publisher_sales_analysis.csv")

        plt.figure(figsize=(12, 6))
        sns.barplot(x=publisher_sales.values, y=publisher_sales.index)
        plt.title("Top 10 Publishers by Global Sales")
        plt.xlabel("Total Global Sales (Millions)")
        plt.ylabel("Publisher")
        save_plot("08_top_publishers.png")



def regional_analysis(data):
    print("\n" + "=" * 70)
    print("6. REGIONAL SALES ANALYSIS")
    print("=" * 70)

    regions = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales"]
    available = [c for c in regions if c in data.columns]
    if not available:
        return

    totals = data[available].sum().sort_values(ascending=False)
    totals.rename("Sales_Millions").to_csv(REPORT_DIR / "regional_sales.csv")

    plt.figure(figsize=(9, 6))
    plt.pie(
        totals.values, labels=totals.index, autopct="%1.1f%%",
        startangle=90, wedgeprops={"edgecolor": "white"}
    )
    plt.title("Regional Share of Recorded Sales")
    save_plot("09_regional_sales_share.png")

    if "Genre" in data.columns:
        regional_genre = data.groupby("Genre")[available].sum()
        regional_genre.to_csv(REPORT_DIR / "regional_genre_sales.csv")

        regional_genre.plot(kind="bar", figsize=(14, 7))
        plt.title("Genre Sales by Region")
        plt.xlabel("Genre")
        plt.ylabel("Sales (Millions)")
        plt.xticks(rotation=40, ha="right")
        plt.legend(title="Region")
        save_plot("10_genre_preferences_by_region.png")



def time_series_analysis(data):
    print("\n" + "=" * 70)
    print("7. TIME SERIES ANALYSIS")
    print("=" * 70)

    if not {"Year", "Global_Sales"}.issubset(data.columns):
        return

    yearly = (
        data.dropna(subset=["Year"])
        .groupby("Year")["Global_Sales"]
        .sum().reset_index()
    )
    yearly.to_csv(REPORT_DIR / "yearly_global_sales.csv", index=False)

    plt.figure(figsize=(14, 6))
    sns.lineplot(data=yearly, x="Year", y="Global_Sales", marker="o")
    plt.title("Global Video Game Sales by Release Year")
    plt.xlabel("Release Year")
    plt.ylabel("Global Sales (Millions)")
    plt.savefig(PLOTS_DIR / "11_yearly_global_sales.png", bbox_inches="tight")
    plt.close()



def correlation_analysis(data):
    print("\n" + "=" * 70)
    print("8. CORRELATION ANALYSIS")
    print("=" * 70)

    columns = ["NA_Sales", "EU_Sales", "JP_Sales",
               "Other_Sales", "Global_Sales"]
    available = [c for c in columns if c in data.columns]
    corr = data[available].corr()
    corr.to_csv(REPORT_DIR / "sales_correlation.csv")

    plt.figure(figsize=(9, 7))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f",
                linewidths=0.5, vmin=-1, vmax=1)
    plt.title("Correlation Matrix of Regional and Global Sales")
    save_plot("12_sales_correlation_heatmap.png")



def generate_insights(data):
    print("\n" + "=" * 70)
    print("9. KEY STATISTICAL INSIGHTS")
    print("=" * 70)

    lines = [
        "VIDEO GAME SALES - KEY STATISTICAL INSIGHTS",
        "=" * 55,
        f"Number of records: {len(data):,}",
        f"Unique game titles: {data['Name'].nunique(dropna=True):,}"
        if "Name" in data else "",
        f"Total recorded global sales: {data['Global_Sales'].sum():,.2f} million"
        if "Global_Sales" in data else "",
    ]

    if {"Name", "Global_Sales"}.issubset(data.columns):
        valid = data.dropna(subset=["Global_Sales"])
        if not valid.empty:
            best = valid.loc[valid["Global_Sales"].idxmax()]
            lines += [
                "",
                "Best-selling record:",
                f"Game: {best.get('Name', 'N/A')}",
                f"Platform: {best.get('Platform', 'N/A')}",
                f"Global sales: {best['Global_Sales']:.2f} million",
            ]

    if {"Genre", "Global_Sales"}.issubset(data.columns):
        genre = data.groupby("Genre")["Global_Sales"].sum().idxmax()
        lines.append(f"Top genre by total sales: {genre}")

    if {"Platform", "Global_Sales"}.issubset(data.columns):
        platform = data.groupby("Platform")["Global_Sales"].sum().idxmax()
        lines.append(f"Top platform by total sales: {platform}")

    if {"Publisher", "Global_Sales"}.issubset(data.columns):
        publisher = data.groupby("Publisher")["Global_Sales"].sum().idxmax()
        lines.append(f"Top publisher by total sales: {publisher}")

    text = "\n".join(line for line in lines if line != "")
    print(text)
    (REPORT_DIR / "key_insights.txt").write_text(text, encoding="utf-8")



def main():
    print("\nVIDEO GAME SALES - PROFESSIONAL EDA")
    print("=" * 70)

    df = load_dataset()
    data_understanding(df)
    cleaned_df = data_quality(df)
    univariate_analysis(cleaned_df)
    bivariate_analysis(cleaned_df)
    regional_analysis(cleaned_df)
    time_series_analysis(cleaned_df)
    correlation_analysis(cleaned_df)
    generate_insights(cleaned_df)

    print("\n" + "=" * 70)
    print("[SUCCESS] EDA PROJECT COMPLETED")
    print(f"Dataset and cleaned copy: {DATA_DIR.resolve()}")
    print(f"Charts: {PLOTS_DIR.resolve()}")
    print(f"Reports: {REPORT_DIR.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()
