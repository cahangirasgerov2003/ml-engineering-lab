import kaggle
import matplotlib

matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error

plt.rcParams.update({
    'font.size': 18
})

def print_debug_info(df: pd.DataFrame, name: str) -> None:
    print(f"\nDebug info for {name}:")

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nData types")
    print(df.dtypes)

    print("\nMissing values")
    print(df.isna().sum())


def plot_store_data(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize = (20, 10))
    ax: Axes
    ax.plot(df["ds"], df["y"], linewidth = "2", linestyle = ":", color = "tab:red", label = "Actual sales", marker = "o", markerfacecolor = "tab:blue", markeredgecolor = "white")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.set_title("Store Sales Over Time")

    ax.yaxis.set_major_formatter(
       matplotlib.ticker.StrMethodFormatter('{x:,.0f}')
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig("./src/images/store_data.png", dpi = 150)

    # plt.show() 

    plt.close(fig = fig)


def plot_forecast(train_data: pd.DataFrame, test_data: pd.DataFrame, predicts:pd.DataFrame) -> None:
    # Ensure data types are consistent
    # train_data = train_data.apply(pd.to_numeric, errors = "coerce")
    # test_data = test_data.apply(pd.to_numeric, errors = "coerce")
    # predicts = predicts.apply(pd.to_numeric, errors = "coerce")

    train_data = train_data.dropna(subset=["ds", "y"])
    test_data = test_data.dropna(subset=["ds", "y"])
    predicts = predicts.dropna(subset=["ds", "yhat", "yhat_lower", "yhat_upper"])

    fig, ax = plt.subplots(figsize = (20, 10))
    ax: Axes
    ax.plot(
        test_data["ds"],
        test_data["y"],
        linewidth = 2, 
        linestyle = ":", 
        color = "tab:red", 
        label = "Truth", 
        marker = "o", 
        markerfacecolor = "tab:blue",
        markeredgecolor = "white",
        alpha = 0.9
    )

    ax.plot(
            predicts["ds"],
            predicts["yhat"],
            linewidth = 2, 
            linestyle = "-", 
            color = "tab:red", 
            label = "Forecast", 
            marker = "s", 
            markerfacecolor = "purple",
            markeredgecolor = "white",
            alpha = 1
    )


    # print(predicts["ds"].dtypes)
    # print(len(predicts["yhat"]), len(predicts["yhat_lower"]), len(predicts["yhat_upper"]))
    # print(predicts["yhat"].dtypes, predicts["yhat_lower"].dtypes, predicts["yhat_upper"].dtypes)
    # print(predicts["yhat"][:2], predicts["yhat_lower"][:2], predicts["yhat_upper"][:2])

    ax.fill_between(x=predicts["ds"], y1=predicts["yhat_upper"].to_numpy(dtype=float), y2=predicts["yhat_lower"].to_numpy(dtype=float), color="tab:red", alpha = 0.15, label='95% Uncertainty Interval')

    train_recent = train_data.tail(100)

    ax.plot(
            train_recent["ds"],
            train_recent["y"],
            linewidth = 2, 
            linestyle = ":", 
            color = "tab:blue", 
            label = "Train data", 
            marker = "o", 
            markerfacecolor = "tab:blue",
            markeredgecolor = "white",
            alpha = 0.9
        )

    ax.tick_params(axis="x", labelrotation = 45)
    ax.set_xlabel("Date", labelpad=20)
    ax.set_ylabel("Sales", labelpad=20)
    ax.set_title("Store Sales Over Time", pad=20)

    plt.tight_layout()

    ax.yaxis.set_major_formatter(
        matplotlib.ticker.StrMethodFormatter('{x:,.0f}')
    )

    ax.legend()

    # plt.show()

    fig.savefig("./src/images/store-data-forecast.png", dpi = 150)
    plt.close(fig=fig)




def evaluate_model(test_data: pd.DataFrame, train_data: pd.DataFrame , predicts: pd.DataFrame) -> None:
    # Mean baseline
    # predicts["yhat"] = train_data["y"].mean()

    # Previous observation
    # previous_observation = train_data["y"].iloc[-1:]
    # previous_observation = pd.concat([
    #     previous_observation,
    #     test_data["y"][:-1]
    # ]).reset_index(drop=True)
    # predicts["yhat"] = previous_observation


    mae = mean_absolute_error(test_data["y"], predicts["yhat"])
    rmse = np.sqrt(mean_squared_error(test_data["y"], predicts["yhat"]))

    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")


def train_and_predict(df: pd.DataFrame, train_fraction: float, seasonality: dict) -> tuple:
  train_index = int(df.shape[0] * train_fraction)
  train_data = df.iloc[0:train_index, :]
  test_data = df.iloc[train_index::, :]

  model = Prophet(yearly_seasonality = seasonality["yearly"], 
                  weekly_seasonality= seasonality["weekly"], 
                  daily_seasonality= seasonality["daily"], 
                  interval_width=0.95)
  model.fit(train_data)
  predicts = model.predict(test_data)
  evaluate_model(test_data, train_data, predicts)
  return (predicts, train_index, train_data, test_data)
  

def prep_store_data(df: pd.DataFrame, store_id: int = 4, store_open: int = 1) -> pd.DataFrame:
    df = df.copy()

    df["Date"] = pd.to_datetime(df["Date"])

    df = df.rename(columns={"Date": "ds", "Sales": "y"})

    mask = (
        (df["Store"] == store_id) & (df["Open"] == store_open)
    )

    df_store = df.loc[mask].sort_values("ds").reset_index(drop = True)

    return df_store
    

def download_from_kaggle(dataset_ref: str = "pratyushakar/rossmann-store-sales") -> None:
    api = kaggle.api
    print(api.get_config_value("username"))
    api.dataset_download_files(
        dataset_ref,
        path="./src/data",
        quiet=False,
        unzip=True
    )
    

if __name__ == "__main__":
    import logging
    from pathlib import Path
    
    logging.basicConfig()
    logging.getLogger().setLevel(level=logging.INFO)
    
    
    file_name = "train.csv"

    data_path = Path(__file__).resolve().parent / "src" / "data" / file_name


    if data_path.exists():
        logging.info('Dataset found, reading into pandas dataframe')  # noqa: LOG015

        df = pd.read_csv(data_path, low_memory=False)
    else:
        logging.info('Dataset not found, downloading ...')  # noqa: LOG015
        download_from_kaggle()
        logging.info('Reading dataset into pandas dataframe ...')  # noqa: LOG015
        df = pd.read_csv(data_path)
        
df = prep_store_data(df)

seasonality = {
    'yearly': True,
    'weekly': True,
    'daily': False
}

predicts, train_index, train_data, test_data = train_and_predict(df, 0.8, seasonality)
# print(test_data["y"].describe())

plot_forecast(train_data, test_data, predicts)
# plot_store_data(df)
