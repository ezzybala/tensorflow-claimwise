
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

def load_data(file_path, freq_name, sev_name):
    freq = pd.read_csv(
        file_path + "/" + freq_name
    )

    sev = pd.read_csv(
        file_path + "/" + sev_name
    )

    return freq, sev


def integrate_data(freq, sev):

    claims = sev.merge(
        freq,
        on="IDpol",
        how="left",
        validate="many_to_one",
        indicator=True
    )

    # Audit unmatched claim records
    unmatched = claims[
        claims["_merge"] != "both"
    ]

    print(
        "Unmatched severity records:",
        len(unmatched)
    )

    # Retain claims with corresponding policy data
    claims = claims[
        claims["_merge"] == "both"
    ].copy()

    claims.drop(
        columns=["_merge"],
        inplace=True
    )

    return claims

def split_data(claims):

    # First: separate the test policies
    splitter_test = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15,
        random_state=42
    )

    train_val_idx, test_idx = next(
        splitter_test.split(
            claims,
            groups=claims["IDpol"]
        )
    )

    train_val = claims.iloc[train_val_idx]
    test = claims.iloc[test_idx]

    # Second: separate validation from training
    splitter_val = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15 / 0.85,
        random_state=42
    )

    train_idx, val_idx = next(
        splitter_val.split(
            train_val,
            groups=train_val["IDpol"]
        )
    )

    train = train_val.iloc[train_idx]
    val = train_val.iloc[val_idx]

    return (
        train.copy(),
        val.copy(),
        test.copy()
    )


# if __name__ == "__main__":

#     freq, sev = load_data()

#     claims = integrate_data(freq, sev)

#     print("Integrated dataset:", claims.shape)

#     print(claims.head())

#     train, val, test = split_data(claims)

#     # print("Training set:", train.shape)
#     # print("Validation set:", val.shape)
#     # print("Test set:", test.shape)

#     train_ids = set(train["IDpol"])
#     val_ids = set(val["IDpol"])
#     test_ids = set(test["IDpol"])

#     assert train_ids.isdisjoint(val_ids)
#     assert train_ids.isdisjoint(test_ids)
#     assert val_ids.isdisjoint(test_ids)

#     print("Training:", train.shape)
#     print("Validation:", val.shape)
#     print("Testing:", test.shape)

#     print("Policy leakage checks passed.")