#!/bin/bash
# Download the source documents for Planning Copilot into data/raw/<company>/
# and write data/sources.csv. Run from the repo root:  bash scripts/download_data.sh
# Files that already exist are skipped, so it is safe to run again.

cd "$(dirname "$0")/.." || exit 1
UA="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
TODAY=$(date +%Y-%m-%d)
SOURCES=data/sources.csv
mkdir -p data/raw/tsmc data/raw/mediatek data/raw/asml
echo "filename,company,period,doc_type,url,downloaded" > "$SOURCES"

T=https://investor.tsmc.com/english/encrypt/files/encrypt_file/reports
M1="https://www.mediatek.com/hubfs/MediaTek-Assets/Pdfs/Quarterly%20Earnings%20Release"
M2="https://www.mediatek.com/hubfs/MediaTek%20Assets/Pdfs/Quarterly%20Earnings%20Release"
A=https://investor.asml.com/static-files

ok=0; fail=0
# company|period|doc_type|ext|url
while IFS='|' read -r company period doctype ext url; do
  [ -z "$company" ] && continue
  name="${company}_${period}_${doctype}.${ext}"
  out="data/raw/${company}/${name}"
  if [ ! -s "$out" ]; then
    curl -sSfL -A "$UA" --retry 2 -m 300 -o "$out" "$url" || rm -f "$out"
    sleep 1
  fi
  if [ -s "$out" ] && { [ "$ext" != "pdf" ] || [ "$(head -c 4 "$out")" = "%PDF" ]; }; then
    echo "OK    $name"
    echo "${name},${company},${period},${doctype},\"${url}\",${TODAY}" >> "$SOURCES"
    ok=$((ok+1))
  else
    rm -f "$out"
    echo "FAIL  $name   <- download by hand: $url"
    fail=$((fail+1))
  fi
done << LIST
tsmc|2026Q3|management_report|pdf|$T/2026-10/f83780000ddc0c3b48e57a87eab6814c4ab35058/3Q26%20ManagementReport.pdf
tsmc|2026Q3|presentation|pdf|$T/2026-10/9f58506f6f114f91cefbf86820cc63297b39b130/3Q26%20Presentation%20%28E%29.pdf
tsmc|2026Q3|transcript|pdf|$T/2026-10/eba4fac72873bf546b669bd2b5d973df5c93215d/TSMC%203Q26%20Transcript.pdf
tsmc|2026Q2|management_report|pdf|$T/2026-07/6f49632674bd2d0fd48cb65aaf89ec6ab510b559/2Q26%20ManagementReport.pdf
tsmc|2026Q2|presentation|pdf|$T/2026-07/0e4d9625c9ef46521afd54002f835e45a9035043/2Q26%20Presentation%20%28E%29.pdf
tsmc|2026Q2|transcript|pdf|$T/2026-08/3e494f0c14dd0890f897aa044415e21d93486cc4/TSMC%202Q26%20Transcript.pdf
tsmc|2026Q1|management_report|pdf|$T/2026-04/5508a9df8981f587c73dbfaf9f577f142e22bbb1/1Q26ManagementReport.pdf
tsmc|2026Q1|presentation|pdf|$T/2026-04/a7e3abe65a3fbc342aa55f9f53a5490dd621c1ac/1Q26%20Presentation%20%28E%29.pdf
tsmc|2026Q1|transcript|pdf|$T/2026-04/3cef85204275f94fd111485cfdf4adb3c0263c45/TSMC%201Q26%20Transcript.pdf
tsmc|2025Q4|management_report|pdf|$T/2026-01/00fe50f72b38d74e6b9b066398f020f337cd4e9d/4Q25%20Management%20Report.pdf
tsmc|2025Q4|presentation|pdf|$T/2026-01/bb5dd5e3537d7661e694fa2588e7a29f7c0410e6/4Q25%20Presentation%20%28E%29.pdf
tsmc|2025Q4|transcript|pdf|$T/2026-01/51d09df96cd89ac19d65af39032b038dc2896a24/TSMC%204Q25%20Transcript.pdf
tsmc|2025|annual_report|pdf|https://investor.tsmc.com/sites/ir/annual-report/2025/2025%20TSMC%20Annual%20Report.E.pdf
tsmc|historical|operating_data|xlsx|https://investor.tsmc.com/english/encrypt/files/encrypt_file/historicalinformation/Historical_Operating_Data_135.xlsx
mediatek|2026Q3|presentation|pdf|$M1/2026/Quarterly%20Earnings%20Release-2026Q3/Presentation.pdf
mediatek|2026Q3|press_release|pdf|$M1/2026/Quarterly%20Earnings%20Release-2026Q3/Press%20Release.pdf
mediatek|2026Q3|transcript|pdf|$M1/2026/Quarterly%20Earnings%20Release-2026Q3/Transcript.pdf
mediatek|2026Q2|presentation|pdf|$M2/2026/Quarterly%20Earnings%20Release-2026Q2/Presentation.pdf
mediatek|2026Q2|press_release|pdf|$M2/2026/Quarterly%20Earnings%20Release-2026Q2/Press%20Release.pdf
mediatek|2026Q2|transcript|pdf|$M2/2026/Quarterly%20Earnings%20Release-2026Q2/Transcript.pdf
mediatek|2026Q1|presentation|pdf|$M2/2026/Quarterly%20Earnings%20Release-2026Q1/Presentation.pdf
mediatek|2026Q1|press_release|pdf|$M2/2026/Quarterly%20Earnings%20Release-2026Q1/Press%20Release.pdf
mediatek|2026Q1|transcript|pdf|$M2/2026/Quarterly%20Earnings%20Release-2026Q1/Transcript.pdf
mediatek|2025Q4|presentation|pdf|$M2/2025/Quarterly%20Earnings%20Release-2025Q4/Presentation.pdf
mediatek|2025Q4|press_release|pdf|$M2/2025/Quarterly%20Earnings%20Release-2025Q4/Press%20Release.pdf
mediatek|2025Q4|transcript|pdf|$M2/2025/Quarterly%20Earnings%20Release-2025Q4/Transcript.pdf
mediatek|2025|annual_report|pdf|https://www.mediatek.com/hubfs/728015/MediaTek%20Assets/Pdfs/Annual%20Reports/2025-English-Annual-Report.pdf
mediatek|2026|monthly_revenue|pdf|https://www.mediatek.com/hubfs/MediaTek-Assets/Pdfs/Monthly%20Reports/2026/2026%20Conslolidated%20financial%20details.pdf
mediatek|2025|monthly_revenue|pdf|https://www.mediatek.com/hubfs/MediaTek-Assets/Pdfs/Monthly%20Reports/2025/2025-Conslolidated-financial-details.pdf
asml|2026Q3|press_release|pdf|$A/1b28fd8d-b513-476a-85a3-58f046d8a1df
asml|2026Q3|presentation|pdf|$A/44d4bee1-b2f9-41b7-b3f8-1bf28f993fe6
asml|2026Q3|prepared_remarks|pdf|$A/40c56a6b-1460-4f69-9340-6a869560d24b
asml|2026Q3|video_transcript|pdf|$A/7ec38683-352c-4cc9-923e-c2af8199e876
asml|2026Q2|press_release|pdf|$A/4fe3450c-f56c-473d-809a-3a7ae2b7fab3
asml|2026Q2|presentation|pdf|$A/eee8b127-1abd-4748-8dc0-c25554a2628c
asml|2026Q2|prepared_remarks|pdf|$A/ff93f026-64af-434c-b015-2eacae2ce474
asml|2026Q2|video_transcript|pdf|$A/a452e966-8744-431f-a3e5-037108334785
asml|2026Q1|press_release|pdf|$A/928c4fda-b334-43e2-a5f0-b3c8413255c4
asml|2026Q1|presentation|pdf|$A/0d685898-3b07-4658-8037-d60d422e66d2
asml|2026Q1|prepared_remarks|pdf|$A/26c1a92e-56cc-4e01-b607-ca36917b2a0c
asml|2026Q1|video_transcript|pdf|$A/c41c7866-f690-45df-b21c-192fa2aaa43b
asml|2025Q4|press_release|pdf|$A/cb0839f6-8180-4c98-ba1a-a43348c3421d
asml|2025Q4|presentation|pdf|$A/ed9e64a6-1bdc-4d9b-aa24-85108c2e31c9
asml|2025Q4|prepared_remarks|pdf|$A/c9ebcc25-6d74-47a6-8a4c-e64800c951cb
asml|2025Q4|video_transcript|pdf|$A/8bafa389-d763-475e-a7cc-b468ecd9e912
asml|2025|annual_report|pdf|$A/2ad61577-1882-4473-8a69-bbaced05e0a4
LIST

echo
echo "Done: $ok downloaded or already present, $fail failed."
echo "Source list written to $SOURCES"
