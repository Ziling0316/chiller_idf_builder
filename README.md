# 冰機 IDF 建置系統

把「送審資料 → 挑範例冰機 → 修正曲線 → 運轉策略 → 排程與溫度 → 設定泵浦 → 檢查 → 輸出 IDF」整理成圖形介面，支援多台冰機。系統只修改建築 IDF 裡的冰機與曲線、冰水迴路的運轉策略、泵浦和冷卻水塔（以及迴路最大流量），其他內容原封不動保留。

## 安裝與啟動

Ø 需要 Python 3.10 以上，以及已安裝的 EnergyPlus（9.4 以後的版本，安裝目錄裡要有 pyenergyplus 資料夾與 Energy+.idd）。EnergyPlus 不能用 pip 安裝，要從官方網站下載安裝程式；系統會直接使用安裝目錄裡的 pyenergyplus，不需要另外安裝 Python 套件。

Ø EnergyPlus 版本要跟建築 IDF 的 Version 一致，不然 EnergyPlus 會直接停止。如果要沿用既有的 RL 建築檔，請安裝同一個版本，或用 EnergyPlus 內附的 IDFVersionUpdater 把建築檔轉到新版本。

Ø 用 uv（建議）：在這個資料夾執行 `uv sync` 安裝套件，再執行 `uv run streamlit run app.py`，瀏覽器會自動開啟介面。套件版本記錄在 pyproject.toml 與 uv.lock，Python 版本記錄在 .python-version（3.12），uv 會自動準備對應的 Python。

Ø 用 pip：執行 `pip install -r requirements.txt`，再執行 `streamlit run app.py`。

Ø 跑測試：`uv run python tests/test_pipeline.py`、`uv run python tests/test_app.py`（測試用假的 EnergyPlus，不需要真的安裝）。

Ø 可以先設定環境變數 ENERGYPLUS_DIR 指向 EnergyPlus 安裝目錄；沒有設定的話，系統會自動在常見位置尋找，也可以在介面上直接輸入。

## 使用流程

Ø 0 專案設定：指定 EnergyPlus 安裝目錄、氣象檔、建築 IDF，再建立案場的冰機清單（幾台、各叫什麼名稱）。

Ø 範例冰機資料集固定使用 EnergyPlus 安裝目錄的 DataSets/Chillers.idf；還沒設定 EnergyPlus 時，先用系統內附的同一份資料，讓冰機資料與曲線可以先操作。

Ø 氣象檔一律上傳自己的 EPW（例如基隆 TMYx），上傳的檔案存在 .cache/weather。

Ø 設計日：建築檔原本的設計日（範例建築多半是美國城市）與 Site:Location 一律換成氣象檔的，不提供關閉選項。EnergyPlus 決定 autosize 設備大小時只看 IDF 裡的 SizingPeriod:DesignDay，不會讀 EPW 檔頭，所以系統直接讀 EPW 第二行的 DESIGN CONDITIONS（ASHRAE 氣候設計資料），寫成全年暖房 99.6% 與冷房 0.4% 乾球（配平均同時濕球）兩個設計日，數值跟 .ddy 檔一樣，不需要另外準備 .ddy。少數 EPW 的這一行是空的，才從逐時資料估算（只用一年資料，可能差 1°C 左右）。

Ø 建築 IDF 一律上傳自己的檔案（之後由建築系統產生；目前也可以上傳 EnergyPlus 安裝目錄 ExampleFiles 裡的範例建築）。建築檔的 IDF 版本要跟安裝的 EnergyPlus 一致。

Ø 建築負載跟冰機總能力：在步驟 7 數值檢查那一頁按「計算建築的冰水迴路尖峰負載」，系統用 EnergyPlus 跑一次系統產生的 IDF（已套用步驟 5 的室內溫度、運轉時間與冰水出水溫度；氣象檔 6/1～9/30 整個夏天，或設計日），取冰水迴路尖峰負載並標出發生時間（冰機真正要處理的冷量，包含新風、除濕和風扇熱），除以冰機清單的額定能力加總。超過 100% 標要修正（冰機會一直滿載還追不上），低於 50% 標要注意（冰機偏大）。結果依「建築檔＋步驟 5 的設定」存在 .cache/building_loads.json：步驟 5 改過要重新計算；步驟 1～4、6 是供冷端，不影響建築要多少冷量，改了不用重算。

Ø 建築檔的處理方式：載入後先只保留一台冰機當「範本」和一座冷卻水塔，冰機清單裡的每一台冰機都照範本冰機的接管方式建立（冰水側與冷卻水側各一條並聯的 Branch，加進 BranchList、Splitter、Mixer）。上傳的建築檔會先照原本迴路上的冰機台數與名稱建立清單，再用「＋ 新增冰機」或刪除調整成案場的台數。冰機名稱全部由使用者填，會直接寫進 IDF。

Ø 能用這個流程的建築檔：其他冰機要能自動移除、多的冷卻水塔要能合併、範本冰機要能複製。被 EMS 程式、ComponentSetpoint 或自訂運轉策略控制的冰機，跟冰蓄冷串在同一條 Branch 的冰機，有接熱回收迴路的冰機，以及冷卻水迴路沒有冷卻水塔的建築，上傳後頁面會說明原因並停止。

Ø 1 冰機資料、2 挑選範例冰機、3 修正曲線：每一台冰機分開設定，左側選單切換目前編輯哪一台。

Ø 1 冰機資料：新增的冰機會先帶入中興電工 LMW-200AFV 的送審資料，不同的機型再改成自己的資料。輸入送審資料（冷卻方式、壓縮機、容量調節、馬達型式、額定能力與耗電、水溫、水量、IPLV 四點）。馬達選開放式時，才要填「壓縮機耗電排進冷卻水的比例」（0～1，通常約等於馬達效率；對應 Fraction of Compressor Electric Consumption Rejected by Condenser），半密閉、全密閉固定為 1。IPLV 的測試水溫可以一鍵套用 CNS 12575 表 4。

Ø 2 挑選範例冰機：系統只留壓縮機種類與容量調節方式都跟你一樣的範例（固定條件，不能取消），再用差異分數（w1×能力差比例＋w2×COP差比例＋w3×冰水溫差÷T＋w4×冷卻水溫差÷T）依額定能力、額定 COP、參考條件的差異排序，表格列出曲線有效範圍，使用者勾選一台。

Ø 3 修正曲線：冰機的額定欄位（能力、COP、水溫、水量）不在這頁顯示，產生 IDF 時一律照步驟 1 的資料寫入；冰水出水溫度下限固定 2°C。頁面分三段：3-1 曲線有效範圍；3-2 系統計算（兩條溫度曲線在額定點歸一、用 IPLV 扣除水溫影響後重擬 EIRFPLR）；3-3 PLR 相關欄位：只要填最低卸載比例（預設 0.15，可以修改）（Minimum Unloading Ratio，壓縮機降到底的比例，再低就靠熱氣旁通、耗電不再下降）和最低運轉比例（Minimum Part Load Ratio，預設 0.15，再低就開開停停，不能大於最低卸載比例）；最高負載比例固定 1，最佳負載比例由系統取額定水溫下 COP 最高的負載比例。EIRFPLR 的擬合方式固定：滿載點強制等於 1（滿載耗電跟銘牌一致）、有效範圍從 IPLV 最低負載到 1；有 4 點 IPLV 時先用三次式（通過每一點）；三次式出現負值，或「負載變大耗電反而變小」超過 2%（2% 以內的小起伏可以接受），改用查表（Table:Lookup：扣掉水溫影響後的點用直線連起來，一樣通過每一點，而且一路上升）；扣掉水溫影響後的點本身就不是一路上升時，才用二次式取最接近的平滑曲線。IPLV 的點在 EnergyPlus 眼中的負載比例低於最低卸載比例時（熱氣旁通區），EnergyPlus 會用最低卸載比例查 EIRFPLR，所以擬合時也放在最低卸載比例上（表格的「擬合位置」欄）；低於最低運轉比例時，擬合前先除掉開開停停的時間比例。有效範圍下限會自動延伸到最低卸載比例（曲線在延伸段仍然合理才延伸）。修正有沒有用，看頁面上方的「修正結果檢查」：用 EnergyPlus 的公式重算 IPLV 每一點的耗電，跟送審資料的最大差距（5% 內算好）；溫度曲線圖上的黑色菱形是額定點，修正後兩條曲線在這裡都等於 1；「COP 對負載」分頁把 IPLV 四點畫在模型曲線上。

Ø 4 運轉策略：每台冰機都完成步驟 1～3（填好額定能力與耗電、選好範例冰機）之後才能設定，頁面會列出還沒完成的冰機。EnergyPlus 分兩層決定多台冰機怎麼分負載。第一層是負載區間：每個時間步看冰水迴路的負載落在哪個區間，就開那個區間指定的冰機；EnergyPlus 沒有緩衝區間，負載在切換點附近上下跳時冰機會跟著一開一關。系統讓區間首尾相接、最後一個區間沒有上限，避免負載落在空隙裡一台都不開，或總出力被上限卡住。不分區間時，所有冰機在同一份清單，由使用者排加機順序。第二層是負載分配方式（SequentialUniformPLR、SequentialLoad、Optimal、UniformLoad、UniformPLR），預設 SequentialUniformPLR（依序加機，開著的負載率一樣）；頁面上會用使用者自己的冰機算出五種方式的分配結果，並畫出負載從 0 到總能力時每台冰機的負載率。外氣低溫停機：外氣乾球溫度低於設定值時整個冰水迴路停機（預設 12.7°C，海科館控制程序；不想用就設很低，例如 −30°C），寫成冰水迴路的 AvailabilityManager:LowTemperatureTurnOff（感測一個 OutdoorAir:Node），排在可用性清單最前面（EnergyPlus 由清單裡第一個有動作的管理員決定）。

Ø 5 排程與溫度：設定四季的起始月份、四季冰水出水溫度、四季室內舒適溫度（冷氣溫度）與暖氣開啟溫度，以及冰機、冰水泵、冷卻水泵與冷卻水塔、盤管（空調箱、風機盤管）分平日、週六、週日假日的運轉時間。冰水出水溫度一律由系統設定，四季各一個固定溫度，只能設在所有冰機曲線「冰水出水溫度有效範圍」的交集內；冰水迴路上所有設定溫度（迴路出口與每台冰機出口的 SetpointManager）都改用這個時間表，原本依外氣重設之類的設定也會換掉。RL 程式如果直接改冰水出水溫度，會蓋過這裡的設定，這裡就是沒有 RL 時的基準控制。室內舒適溫度一律由系統設定，會取代建築檔裡所有恆溫器（ThermostatSetpoint）的時間表；暖氣開啟溫度全年一個值，不想開暖氣就設很低（例如 5°C）。運轉時間的做法：冰機用冰水迴路運轉策略的時間表，冰水泵用冰水迴路的 AvailabilityManager:Scheduled，冷卻水泵與冷卻水塔用冷卻水迴路運轉策略的時間表加冷卻水泵的流量時間表，盤管用冰水盤管與風機盤管的可用時間表加空調箱的 AvailabilityManager:Scheduled。運轉時間可以取消「由系統設定」，沿用建築檔原本的設定。數值檢查會提醒冰機開著但泵浦或冷卻水塔沒開的時段。

Ø 6 泵浦與冷卻水塔：冰水泵、冷卻水泵目前都是共用泵浦，最大流量預設帶入所有冰機額定水量的加總；可選定頻或變頻（冰機的 Chiller Flow Mode 會跟著冰水泵設定：變頻 → LeavingSetpointModulated，定頻 → ConstantFlow）、Pump Control Type（下拉選單附中文說明）、耗電曲線一次方／二次方／三次方或自訂。冷卻水塔照設備表：填每一列的編號、座數、每座水量、每座風扇耗電與風扇數，以及設計進水溫度、出水溫度、外氣濕球溫度（預設是海科館的 CT-D1～D2、CT-D3：合計 14,308 LPM、37→32°C、濕球 29°C、5 個風扇共 37.5 kW；換案場時改成新案場的設備表）。產生 IDF 時所有冷卻水塔合併成一座變頻冷卻水塔（CoolingTower:VariableSpeed:Merkel）：設計水量、風扇耗電、風扇數（Number of Cells，Cell Control = MaximalCell）照設備表加總，設計濕球、接近溫度（出水 − 濕球）、溫差（進水 − 出水）照設備表，UA 由 EnergyPlus 依這組設計條件 autosize；風扇耗電比 vs 風量比與三條 UA 修正曲線取自 EnergyPlus 範例。建築檔有冷卻水迴路的 Sizing:Plant 時改成跟設備表一致；沒有的話不新增，也不強制開 plant sizing（以前會新增，有些建築檔會因此出現 MyPlantSizingIndex 的 Severe）。氣象檔算出的 0.4% 設計濕球溫度只當參考。

Ø 冷卻水出水溫度控制：水塔出水溫度 ＝ 室外濕球溫度 ＋ 接近溫度，但不低於下限（預設接近溫度 3°C、下限 21°C，都可以修改）。寫成冷卻水迴路設定點節點上的 SetpointManager:FollowOutdoorAirTemperature（OutdoorAirWetBulb），建築檔原本冷卻水迴路的設定溫度控制會被取代。

Ø 7 檢查：所有數值檢查都集中在這一頁，步驟 1～6 的頁面不另外顯示檢查。數值檢查（建築負載跟冰機總能力是否匹配、建築裡寫死的冰水盤管設計水量加總跟冰機額定冰水量是否相近（0.5～2 倍算正常，全部 autosize 就通過）、每台冰機的歸一、重現 IPLV、曲線趨勢、PLR 欄位關係、最低卸載比例 ≤ IPLV 最低點（用 EnergyPlus 眼中的 PLR 比，超過時提醒）；運轉策略的區間與冰機；泵浦與迴路一致性、冷卻水塔、IDF 版本）與模擬檢查（用 EnergyPlus Python API 跑一段期間，檢查 .err 檔，每台冰機各自抽樣驗算耗電公式、冷卻水溫超出範圍的時數、開關機與能力不足的時數、COP 量級，再看同時運轉的冰機台數與總出力；全部冰機滿載仍壓不到冰水設定溫度的時數超過運轉時數的 5% 時，標成紅色的「不匹配」）。

Ø 8 輸出 IDF：下載修改後的 IDF 與設定檔（JSON，下次可以直接載入；舊版只有一台冰機的設定檔也能載入），並列出這次改了哪些地方。

## 設計重點

Ø 用欄位名稱改 IDF：系統讀取你安裝的 EnergyPlus 的 Energy+.idd，用欄位名稱找位置，不寫死第幾個欄位，所以不同版本的 EnergyPlus 都能正確修改。找不到 EnergyPlus 時才用內附的備用 IDD。

Ø 名稱：冰機名稱是使用者在步驟 0 填的名稱，第一台預設是範本冰機原本的名稱；泵浦保留建築檔原本的名稱。建築檔的冰機不是 Chiller:Electric:EIR 時，會換成 EIR 並更新所有參照。

Ø 運轉策略：冰水迴路原本的運轉策略會換成系統產生的一組（PlantEquipmentOperation:CoolingLoad ＋ 每個區間一份 PlantEquipmentList，全年開），原本沒有用到的舊策略與清單會刪掉；冰水迴路上原本的其他設備（例如區域供冷）不會再被分到負載。

Ø 模擬在獨立的 process 執行（core/sim_worker.py），做法跟 run_episode.py 相同；檢查用的 IDF 另存一份，只改模擬控制與模擬期間，不影響要下載的 IDF。

Ø 冰水迴路的設計條件（寫進冰水迴路的 Sizing:Plant）：設計出水溫度取各台冰機額定冰水出水溫度中最低的，溫差取各台額定溫差（回水 − 出水）依冰水量加權平均。這組條件決定建築裡 autosize 的盤管（空調箱、風機盤管）設計水量，讓建築端跟冰機的水量對得上；建築檔沒有冰水迴路的 Sizing:Plant 時（代表冰水側沒有 autosize 的設備）就不改。各台額定冰水出水溫度不同時，數值檢查會列出說明。


## 資料夾內容

Ø pyproject.toml、uv.lock、.python-version：給 uv 用的套件與 Python 版本設定；requirements.txt 給 pip 用。

Ø app.py：圖形介面。

Ø core/：計算核心。idd.py、idf.py（讀寫 IDF）、dataset.py（範例冰機資料集）、selection.py（排序）、curves.py（歸一、EIRFPLR 重擬、EnergyPlus 耗電公式）、pipeline.py（產生 IDF）、plant_edit.py（移除與複製冰機、合併冷卻水塔、運轉策略、冷卻水塔照設備表、冷卻水出水溫度控制）、operation.py（照 EnergyPlus 原始碼重算多台冰機的負載分配）、weather.py（從氣象檔算設計濕球溫度）、designday.py（從 EPW 產生設計日與地點）、schedules.py（季節溫度、運轉時間、外氣低溫停機）、topology.py（找迴路與泵浦）、buildings.py（掃描範例建築、計算熱負載；介面目前沒有用到）、checks.py（數值檢查）、sim_runner.py、sim_worker.py、sim_analysis.py（模擬檢查）、notes.py（介面上的白話說明）、plots.py（圖表）。

Ø data/：EnergyPlus 範例冰機資料集 Chillers.idf、備用 IDD、範例建築（EnergyPlus 開發版 27.1，版本可能跟你的 EnergyPlus 不同，建議用安裝目錄裡的範例建築）。

Ø tests/：自動測試。test_pipeline.py 用 LMW-200AFV 的數字驗證歸一（0.98196／1.02102）、EIRFPLR 重擬與 IPLV 重現，以及兩台冰機的 IDF（接管、冷卻水塔、運轉策略）與五種負載分配方式；test_app.py 把每一頁跑一遍（兩台冰機）。tests/mock_eplus 是假的 pyenergyplus，只用來測試模擬流程的程式，不代表真實模擬結果。
