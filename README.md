# Commands

## venv

- `.venv\Scripts\activate`: 啟用虛擬環境
- `deactivate`: 停用虛擬環境

## uv

- `uv init`: 初始化當前專案
- `uv venv`: 建立 venv
- `uv add <packages...>`: 新增套件
- `uv remove <packages...>`: 移除套件
- `uv sync`: 安裝所有 project.toml 裡面套件
- `uv lock`: 建立 lockfile
- `uv pip freeze > requirements.txt`: 產出 requirements.txt

### 安裝

- [Github](https://github.com/astral-sh/uv)

```pwsh
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

## 作者與著作權

本專案由 **盧信廷（Lu Bob，GitHub [@luboblu](https://github.com/luboblu)）** 設計與開發。

© 2025–2026 盧信廷 Lu Bob. All rights reserved.

本專案之程式碼、系統設計與文件，著作權及其他智慧財產權均屬作者所有，受中華民國著作權法及相關法律保護。未經作者書面同意，不得重製、改作、散布、公開傳輸或作商業使用。詳見 [LICENSE](LICENSE)。

本專案引用之第三方資料、套件與素材，權利屬原權利人所有，依其授權條款使用。
