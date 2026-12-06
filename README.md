# ascend_neb · Ascend C AIC 版

適用於 Ascend 910B4 的 NEB 主網 KEP1 礦工。768×32 全連接層的前向、權重梯度和誤差傳播使用 INT4 Cube 矩陣指令。前向 Conv1D 的乘加使用 AIV。卷積反向、梯度摺疊和收尾使用 AIC 標量單元。主機端使用 CANN runtime 的 `acl/acl_rt.h` 負責記憶體傳輸與排程，Python 負責礦池協議和資料驗證。

支援 NEB 1.1.0 主網升級。區塊 30419 及以前依高度選用 Kepler 或 TESS，從區塊 30420 起每個 nonce 都使用兩個模型。Ascend 各自計算 Kepler 與 TESS 的梯度 digest，主機依 `BLAKE3(digest_0 || digest_1 || key)` 合成一張 ticket，再比對礦池 target。TESS 在雙模型模式使用 ChaCha8 的第二個區塊。 [NEB 1.1.0](https://github.com/SilasEigen/neb/releases/tag/v1.1.0) · [Combined ticket 規格](https://github.com/SilasEigen/neb/blob/v1.1.0/spec/combined-ticket.md)

## 準備

使用 Linux、Ascend 910B4、相容的驅動及包含 ASC/BiSheng 的 CANN Toolkit。本版建置預設為 `dav-2201`，需要 CMake、C++17 工具鏈與 Python 3.10 以上。主網資料集已包含在 ZIP 中。

```bash
unzip ascend_neb-neb-1.1.0.zip
cd ascend_neb
npu-smi info
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

常見的 CANN 安裝路徑會自動搜尋。自訂安裝請設定實際的 `set_env.sh`：

```bash
export CANN_ENV=/usr/local/Ascend/cann-9.2.1/set_env.sh
```

先用本機 NPU 檢查升級前後的 ticket。自測會使用已附的資料集，比對 NEB 1.1.0 上游 C 參考值，且全程離線。

```bash
bash run.sh --selftest
```

如果更新至既有目錄並保留了舊 `build/`，先執行 `bash build.sh` 重編共享函式庫。

## 正式挖礦

以 K1Pool 中國端點為例，將 `YOUR_POOL_LOGIN.rig1` 換成你的礦池登入字串。

```bash
NEB_ASC_DEVICE=0 bash run.sh \
  --host cn.neb.k1pool.com --port 3370 \
  --worker YOUR_POOL_LOGIN.rig1 --password x
```

首次執行會自動編譯 `build/libneb_kep1_aic_batch.so`。預設使用 Stratum，官方 `neb-pool/1` 端點請加 `--protocol neb-pool`。`NEB_ASC_DEVICE` 是 CANN 可見的邏輯裝置編號。

雙模型工作在 `neb-pool/1` 使用 `slots` 和 `weights_hashes` 陣列。Stratum 將相同陣列放在 `mining.notify` 的第 10 與第 11 個索引，依序放模型雜湊與資料集索引。如果區塊 30420 起收到單模型工作，礦工會回報協議錯誤。

- `[KEP1] ... core=AIC cube=INT4 prepare=AIV batch=16 ready` 表示裝置及資料集已就緒。批次上限取裝置可用 AIC 核數與 16 的較小值。
- `[Job]` 表示收到工作，`[Speed]` 顯示已完成的 nonce/s，`[Submit] accepted` 表示礦池接受一份 share。雙模型模式中，兩個模型都完成才計為一個 nonce。
- 在啟動指令前額外設定 `NEB_CUBE_PROFILE=1` 可查看 `[KEP1 profile]`。各欄位為每 nonce 的攤銷毫秒數，雙模型模式會加總兩個模型的裝置時間。`prepare` 在權重變更時會包含權重打包。比較正式吞吐量時請關閉 profiling。
- 按 `Ctrl+C` 停止。開啟新 shell 後請重新啟用 `.venv`。

## 測試 AIV 前向卷積

重編後先驗證 AIV 的 ticket，再用固定的資料集、模型和 nonce 離線量測。每種模式先暖機一批，再跑指定批數。

```bash
bash build.sh
bash run.sh --selftest
NEB_CUBE_PROFILE=0 bash run.sh --benchmark 64
```

將跑分指令中的 `NEB_CUBE_PROFILE=0` 改成 `NEB_CUBE_PROFILE=1`，可比較每個 nonce 的裝置階段時間。最直接受這個改動影響的是 `prepare`。雙模型模式仍以兩個模型合成一張 ticket 算一次 nonce。正式挖礦啟動時也會顯示 `prepare=AIV`。

AIV 用 UB 暫存取樣視窗，再以向量乘加處理 4 層 Conv1D，輸出仍使用整數右移與裁切，池化相等時選第一個位置。FP32 乘加可精確表示此運算範圍內的所有整數。卷積反向、梯度摺疊與雜湊仍由標量程式執行。此版本已在 CPU 模擬中比對原路徑及參考 ticket，CANN 編譯與 910B4 效能待實機驗證。

## 執行架構

卷積反向直接讀取每個池化視窗的勝出位置，只處理通過裁切遮罩的非零誤差。每個樣本的卷積權重梯度依輸出通道在核內累加，再寫入跨樣本的全域梯度。以 `NEB_CUBE_PROFILE=1` 的 `finish` 欄位比較這段改動前後的耗時。

每個資料集各自快取目前模型及其已打包的前向與反向 INT4 權重，工作區由兩個模型輪流使用。前處理計算 header 雜湊與抽樣索引，後續 kernel 從該 nonce 的工作區讀取。收尾依 Cube 輸出的 tile 順序摺疊 dense 梯度。Cube 把同一批內不同 nonce 的 tile 一起排程，每次 launch 依實際可用 AIC 核數分配工作。

## 建置排查

- 若找不到 ASC 編譯器，確認 `CANN_ENV` 指向正確的 Toolkit，且已安裝開發組件。
- 若找不到 runtime header 或共享庫，將 `NEB_ACL_INCLUDE_DIR` 指向含有 `acl/acl_rt.h` 的 include 目錄，並將 `NEB_ACL_LIBRARY` 設為實際 runtime 共享庫的絕對路徑。
- 更換 CANN 版本時可先把 `build/` 改名保留，再執行 `bash build.sh`。

KEP1、BLAKE3 和 ChaCha8 改編自 NEB 參考實作，授權見 `LICENSE`。Cube 啟動程式依原始 Huawei Ascend C 範例改編，授權聲明保留在 `cube_dense.asc`。
