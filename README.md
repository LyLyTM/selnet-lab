# selnet-lab

Mô phỏng bài báo **"A three-comparator step for selection networks and the
optimality of the median networks on 10, 11 and 12 inputs"**
(Marcos Vinícius Silva Oliveira, arXiv:2612.27521, nộp 16/12/2026):
mọi mạng chọn `t` phần tử lớn nhất trong `n` đầu vào với `4 ≤ t ≤ n−4`
đều có một đầu vào gặp ít nhất ba comparator khi nó là giá trị nhỏ nhất
hoặc lớn nhất, nên kích thước tối thiểu thỏa
`U_t(n) ≥ min{U_t(n−1), U_{t−1}(n−1)} + 3` — hơn bước `+2` đã biết trước
đó một comparator. Hệ quả: mạng trung vị 10/11/12 đầu vào với 22/25/29
comparator là tối ưu, halver 10/12 đầu vào với 20/26 comparator là tối ưu,
và `U_t(n) ≥ 3n−11` khi `t ≥ 4`, `n ≥ 2t`.

> English summary: a toy-scale simulation of the three-comparator step for
> selection networks. Exact image-BFS oracle (the paper's method (a),
> canonical states up to line permutation), Batcher odd-even mergesort with
> greedy redundancy pruning, image-size greedy variants, simulated
> annealing over comparator sequences, the +3 lower-bound recursion
> (one-sided and two-sided/median forms), min/max extreme-path analysis,
> and the naive deletion argument.

## Cài đặt những gì

- **Oracle BFS ảnh chính xác**: trạng thái là ảnh của các lớp trọng lượng
  0–1 modulo hoán vị đường (dạng chuẩn theo nhóm trọng số cột), đúng
  phương pháp (a) của bài báo; tìm kích thước tối thiểu và dựng lại mạng.
- **Xây dựng**: Batcher odd-even mergesort; cắt tỉa tham lam comparator
  thừa (nhiều thứ tự xóa); greedy theo kích thước ảnh (`sum`/`max`/`log`)
  và theo hàm phạt bitset theo đường; simulated annealing trên dãy
  comparator với năng lượng `6·size + penalty`; bubble chọn và cây giải đấu.
- **Cận dưới**: đệ quy bước `+3` của bài báo (dạng một phía và hai phía cho
  trung vị, điều kiện `t1 ≤ n−4`, `t2 ≥ 4`), bước `+2` cũ của Tomar để so
  sánh, cận Alekseev `(n−t)·⌈lg(t+1)⌉`, cận `3n−11`, cơ sở giá trị chính
  xác từ bài báo (bảng 3, `U_4`, `U_5`, `U_6`) và cận tìm kiếm máy tính
  `g(11;4,6) ≥ 26`.
- **Đường cực trị**: đường đi của giá trị nhỏ nhất/lớn nhất từ mỗi đường
  vào, kiểm chứng lemma ba comparator, tính chặt của nó, và luận chứng
  xóa (Lemma 9) bản ngây thơ.

## Phát hiện chính (benchmark 15 bảng, ~170 giây)

- **Chuỗi cận dưới tái lập đúng bài báo**: đệ quy `+3` với cơ sở `U_4` của
  Tomar cho `U_5(10..13) = 20, 23, 26, 29` và `U_6(12) = 26`; dạng hai
  phía cho trung vị `22, 25, 29` (10/11/12 đầu vào) và `≥31` ở 13 đầu
  vào (mạng tốt nhất đã biết 32). Bước `+2` cũ chỉ cho `24, 28, 28` ở
  trung vị 11/12/13 — thiếu đúng comparator mà bài báo bổ sung. Riêng
  trung vị 12 cần thêm cận tìm kiếm máy tính `g(11;4,6) ≥ 26` của bài
  báo; đệ quy thuần chỉ tới 28.
- **Mạng tối ưu không nằm trong khung Batcher**: cắt tỉa Batcher kẹt ở
  halver 10 = 21 (tối ưu 20), trung vị 10 = 24 (tối ưu 22), halver 12 =
  29 (tối ưu 26), trung vị 12 = 32 (tối ưu 29), và 60 thứ tự xóa ngẫu
  nhiên cho cùng một kích thước ở halver/trung vị 10 và trung vị 12 —
  khung Batcher cứng, thứ tự cắt tỉa gần như không quan trọng. Simulated
  annealing thoát được một phần: chạm tối ưu halver 10 = 20 ở 4/6 seed
  và halver 11 = 23, trung vị 10 xuống 23, trung vị 11 xuống 26, halver
  12 xuống 27, trung vị 12 xuống 30 — vẫn còn khoảng cách 1–3 ở các
  trường hợp khó, đúng chỗ bài báo cần tìm kiếm có chứng chỉ. Ở `n ≤ 9`
  cắt tỉa Batcher còn chạm tối ưu (trung vị 8 = 16, trung vị 9 = 19);
  khoảng cách mở ra từ `n = 10`.
- **Oracle BFS bùng nổ đúng như bài báo mô tả**: chính xác tới trung vị 8
  đầu vào = 16 (42.850 trạng thái chuẩn) và halver 8 = 14, `U_3(8) = 13`;
  lên `n = 9, t = 4` số trạng thái theo tầng tăng vọt và không kết thúc
  trong giới hạn đồ chơi — bài báo báo cáo BFS thuần cho `g(10;4,6)` giữ
  tới `6,4·10^8` ảnh, và phải dùng generate-and-prune, giới hạn đường đi
  cùng chứng chỉ kiểm chứng độc lập.
- **Lemma ba comparator gần như luôn chặt ở quy mô bài báo**: trên các
  mạng cắt tỉa với `4 ≤ t ≤ n−4`, đường cực trị tốt nhất bằng đúng 3 ở
  13/15 trường hợp `n ≤ 12` (từ `n = 13` mạng cắt tỉa phình ra, đường
  cực trị tốt nhất thành 4); các đường min/max gần như hằng số 3 trên
  mọi đường vào. Ngoài
  vùng lemma (`t = 3`), đường của giá trị nhỏ nhất bị chặn ở đúng 2
  comparator trong mọi mạng cắt tỉa `n = 7..13` — một phía cực trị đơn lẻ
  không đủ cho bước `+3`, phải dùng cả nhỏ nhất lẫn lớn nhất như bài báo.
- **Luận chứng xóa bản ngây thơ chỉ đúng một phần**: xóa comparator trên
  đường cực trị rồi bỏ đường vào chỉ cho selector `n−1` ở 1–6 trên `n`
  đường vào tùy trường hợp; bản đầy đủ của bài báo còn đổi tên đường dọc
  đường đi. Bất đẳng thức đếm `size − best_extreme ≥ LB(n−1)` vẫn giữ
  trên mọi mạng đã kiểm.
- **Greedy theo kích thước ảnh thắng greedy theo hàm phạt**: điểm `sum`
  và `log` cho halver 9 = 17 = tối ưu `U_4(9)` (hơn cắt tỉa Batcher
  18), nhưng greedy
  trung vị thua cắt tỉa rõ (27 so với 24 ở `n = 10`); greedy theo hàm
  phạt bitset kẹt cực trị địa phương và tệ nhất trong các biến thể.
  Greedy có nhiễu phá hòa + cắt tỉa không bao giờ chạm tối ưu ở các mốc
  10/12 đầu vào.
- **Cận `3n−11` chỉ thắng ở vùng giữa**: cận Tomar cho `t = 5` bằng
  `3n−11` khi `21 ≤ n ≤ 40` và vượt từ `n = 41`; cận Alekseev
  `(n−t)⌈lg(t+1)⌉` với `t = 5,6,7` có cùng hệ số góc 3 nên không bao
  giờ vượt `3n−11`, nhưng từ `t = 8` hệ số góc thành 4 và vượt khi `n`
  đủ lớn (`t = 8`: từ `n = 22`) — đúng vùng áp dụng bài báo nêu
  (halver `10 ≤ n ≤ 36`).
- **Chọn rẻ hơn sắp xếp nhiều, nhưng độ sâu phải trả giá**: ở `n = 10`,
  sắp xếp tối ưu 29 comparator, halver 20, trung vị 22; mạng SA nhỏ
  hơn phải trả độ sâu: halver 16 SA 47 comparator nhưng độ sâu 19, so
  với cắt tỉa 49 comparator độ sâu 10 — tối ưu kích thước và tối ưu độ
  sâu là hai mục tiêu khác nhau.

## Chạy

```bash
python3 -m unittest discover -s tests   # 32 test
python3 benchmarks/bench_selnet.py      # 15 bảng benchmark
```

Chỉ dùng thư viện chuẩn Python ≥ 3.10. Mọi mạng xây dựng đều được kiểm
chứng bằng nguyên lý 0–1 trên đúng các lớp trọng lượng cần thiết
(`C(n,t)` input thay vì `2^n`).

## Nguồn

- Marcos Vinícius Silva Oliveira, arXiv:2612.27521 (abstract + full text
  HTML đã đọc trực tiếp). Giá trị chính xác `U_4/U_5/U_6`, bảng
  `g(n;t1,t2)` cho `n = 9, 10`, cận `g(11;4,6) ≥ 26` và số liệu tìm kiếm
  máy tính trích từ bài báo; kích thước mạng sắp xếp tối thiểu `S(n)`,
  `n ≤ 12`, theo văn liệu chuẩn được bài báo dẫn. Số liệu của bài báo là
  do tác giả công bố; phần mô phỏng ở đây tự kiểm chứng độc lập ở quy mô
  đồ chơi và ghi rõ chỗ nào chưa tái lập được (tìm kiếm chứng chỉ ở
  `n ≥ 9` cho `t = 4`, luận chứng xóa đầy đủ).
