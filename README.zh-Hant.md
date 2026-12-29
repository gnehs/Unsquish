# Unsquish

[English](README.md) | 繁體中文

Unsquish 在 Apple silicon Mac 上用 [RelayVSR](https://github.com/kopperx/RelayVSR) 把影片和圖片放大 ×2 或 ×4；機型的 GPU 若有 neural accelerators（M5 以後），就會用上它們。它是一個 Mac App，有批次佇列和即時前後對照預覽，背後還會執行 `relayvsr` 指令，後者是從 PyTorch 移植到 Rust 與 [MLX](https://github.com/ml-explore/mlx) 的版本。

![Unsquish 正在把 540p 影片放大 ×4，左邊是佇列，右邊是最新一格的前後對照預覽](docs/app.zh-Hant.webp)

在 M5 Pro 上，80 格的 960×540 示範影片放大 ×4（到 3840×2160）約 50 秒，×2 則是 11 到 14 秒。PyTorch MPS 版本放大 ×4 要 240 秒。M1 到 M4 沒有 neural accelerators，會走較慢的路徑：在同一台 M5 Pro 上，這條路徑 ×4 要 153 秒、×2 要 35 秒，記憶體也多用 4 GB。目前還沒有在 M1 到 M4 實機上量測過。

另有快速模式，改用 macOS 內建的超解析，不跑 RelayVSR。同一段影片放大 ×4 約 2.4 秒、×2 約 0.7 秒，細節較少，不用下載模型。平衡模式用的是 macOS 品質較高的超解析，邊緣更乾淨，×4 和 ×2 都約 11 秒，首次使用時 macOS 會下載模型。

## 安裝

```bash
brew install --cask gnehs/tap/unsquish
```

或從 [Releases](https://github.com/gnehs/Unsquish/releases) 下載磁碟映像檔，把 Unsquish 拖進「應用程式」，再用 `brew install ffmpeg` 安裝 ffmpeg。App 沒有經過公證，下載的版本需要先執行一次：

```bash
xattr -dr com.apple.quarantine /Applications/Unsquish.app
```

需要 Apple silicon Mac、macOS 26.2 以上，每個模型約佔 10 GB 磁碟空間。540p 影片放大 ×4 時，GPU 記憶體峰值在 M5 上是 19 GB，其他晶片是 23 GB，所以 16 GB 的 Mac 比較適合 ×2。任務第一次需要某個模型時，App 會先詢問，再從 Hugging Face 下載。

## 速度

在 M5 Pro 上用 ×4 放大 80 格的示範影片，比較 RelayVSR 的三種實作：[`inference/`](inference/README.md) 裡跑在 MPS 上的 PyTorch 參考實作、Swift 與 MLX 的移植版 [mlx-relayvsr-swift](https://github.com/xocialize/mlx-relayvsr-swift)（commit `0327261`），以及 Unsquish。270p 那一列是同一段影片用 Lanczos 縮小後的版本。

| 輸入 → 輸出 | PyTorch MPS | mlx-relayvsr-swift | Unsquish |
|---|---|---|---|
| 480×270 → 1920×1080 | 48 秒，14.2 GiB | 49 秒，15.2 GiB | 9.4 到 12.8 秒，9.5 GiB |
| 960×540 → 3840×2160 | 240 秒，27.3 GiB | 732 秒，36.7 GiB | 50 秒，18.9 GiB |

記憶體是 GPU 記憶體峰值。PyTorch 的時間包含影片的解碼與編碼；另外兩者只計算模型處理已載入記憶體的影格。mlx-relayvsr-swift 用預設精度（Wan 為 bf16、Flash 為 fp16）透過 `relayvsr-smoke run` 執行，540p 時行程峰值達 51 GB，有一部分被移到 swap。它的兩個模型都用 MLX 的稠密 attention 加上窗口遮罩，計算量隨每格 token 數的平方成長。Unsquish 的融合 Metal kernel 只讀每個 query 自己的窗口，Wan 的投影也以 int8 在 neural accelerators 上執行。

## 專案結構

| 資料夾 | 內容 |
|---|---|
| [`app/`](app/README.md) | Mac App，用 [nsh](https://nsh.dev/) 以 TSX 撰寫：佇列、預覽、設定與模型下載。 |
| [`crates/relayvsr/`](crates/relayvsr/README.md) | Rust 與 MLX 的移植版和 `relayvsr` 指令：模型、影片與圖片讀寫、速度與記憶體量測。 |
| [`kernels/`](kernels) | 兩個模型共用的融合窗口 attention Metal kernel，附 Python 參考實作與測試。 |
| [`inference/`](inference/README.md) | 上游的 PyTorch 版 RelayVSR，修改成可在 MPS 上執行。移植版以它為對照測試，測試用的 fixture 也由它錄製。 |
| `scripts/` | `package-macos.sh` 建置 App 與磁碟映像檔；`batch-test.sh` 透過 App 跑一批任務；`gpu.sh` 避免 GPU 工作互相重疊。 |

## 從原始碼建置

需要 Rust、Xcode 的 Metal toolchain（`xcodebuild -downloadComponent MetalToolchain`）、ffmpeg 和 nsh（`brew install longbridge/tap/nsh`）：

```bash
cargo install --path crates/relayvsr --bin relayvsr --target-dir target
```

```bash
cd app && nsh run
```

`scripts/package-macos.sh` 會在 `target/package` 建置內含 `relayvsr` 的 App 和磁碟映像檔。

## 發布

推送 `0.1.0` 這類版本 tag 會執行 `.github/workflows/release.yml`：在 macOS 26 runner 上打包 App，把磁碟映像檔發布成 GitHub release，並更新 [gnehs/homebrew-tap](https://github.com/gnehs/homebrew-tap) 裡的 Homebrew cask。含連字號的 tag（例如 `0.2.0-beta.1`）會發布為 pre-release，不會更新 cask。
