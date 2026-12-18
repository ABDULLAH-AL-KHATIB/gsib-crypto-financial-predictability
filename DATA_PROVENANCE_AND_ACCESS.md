# Data provenance and access

## Inputs used in the archived run

Provider: Yahoo Finance via yfinance.  
Download adjustment: `auto_adjust=True`.  
Start date: 2020-01-01 inclusive.  
End date: 2026-12-01 exclusive.  
Common matched sample: 2020-01-03 to 2026-11-30 (1,736 dates).  

Macro tickers: `^GSPC`, `^VIX`, `^TNX`, `BTC-USD`, `GC=F`, `BZ=F`.  
Bank tickers: `JPM`, `BAC`, `C`, `WFC`, `GS`, `MS`, `HSBC`, `UBS`, `BCS`, `DB`.

`BZ=F` is a NYMEX Brent Last Day Financial futures proxy, not ICE Brent spot. The archived OHLC matrices had 1,740 non-missing observations each for BZ=F; all archived BZ=F OHLC values were positive (minimum close $19.33; minimum low $16.00).

## Redistribution restriction

Yahoo Finance states: “You must not redistribute information displayed or provided by Yahoo Finance.” For that reason, this public archive omits the raw OHLC matrices and row-level derived returns, volatilities, and bank panel. The download script is provided so researchers can retrieve their own data snapshot, subject to the provider's terms. Do not upload those local files to GitHub, Zenodo, or this public release without obtaining the necessary permission or a separately licensed dataset.

## Reproducibility caveat

Yahoo Finance data may be revised, adjusted, or unavailable. A new download can therefore differ from the archived run. Record the retrieval timestamp, yfinance version, raw-file hashes, and any changes in ticker coverage when conducting a new run.
