# Kiến Trúc Hệ Thống TDnook — Dual-Engine RAG & LangGraph Agentic Workflow

Tài liệu này mô tả chi tiết kiến trúc, nguyên lý kỹ thuật và quy trình nghiệp vụ của hệ thống **Dual-Engine RAG** vừa được xây dựng trong dự án **TDnook**, tập trung vào cách thức **LangChain** và **LangGraph** vận hành cùng với **Native RAG Pipeline**.

---

## 1. Tổng Quan Kiến Trúc Động Cơ Kép (Dual-Engine Architecture)

Hệ thống được thiết kế theo mẫu thiết kế **Strategy Pattern**, cho phép chạy song song 2 động cơ xử lý tùy theo nhu cầu của Quản trị viên (Admin) hoặc Người dùng (User):

1. **🚀 Native High-Performance RAG (Mặc định)**:
   - Xử lý trực tiếp, tuyến tính 1 bước (Single-step pipeline).
   - Không qua lớp trừu tượng nặng nề, tối ưu hóa độ trễ thấp nhất cho Local LLM (`mlx-lm` trên Apple Silicon Metal hoặc `llama-cpp-python` trên CPU/GPU).
2. **🧠 LangGraph Agentic RAG (Stateful Workflow)**:
   - Xử lý theo đồ thị trạng thái (**StateGraph**).
   - Có cơ chế tự đánh giá chất lượng tài liệu (**Self-Grading**) và vòng lặp tự viết lại câu truy vấn (**Self-Correction Query Rewriting**).
   - Xuất nhật ký từng bước thực thi (**Execution Traces**) phục vụ học tập, theo dõi và debug.

```mermaid
graph TD
    UserQuery(["Người dùng gửi câu hỏi"]) --> Switch{"Bộ Điều Phối (Switch Router)"}
    
    subgraph Engine_Selection ["Cơ Chế Phân Luồng"]
        Switch -->|"Chế độ: Native"| NativePipe["Native RAG Pipeline"]
        Switch -->|"Chế độ: LangGraph"| GraphPipe["LangGraph StateGraph Engine"]
    end

    subgraph Native_Flow ["Luồng Native (Tối giản & Nhanh)"]
        NativePipe --> N1["1. Kiểm tra Guardrail / FAQ"]
        N1 --> N2["2. Semantic Vector Search (ChromaDB)"]
        N2 --> N3["3. LLM Sinh Câu Trả Lời (1-Turn)"]
    end

    subgraph LangGraph_Flow ["Luồng LangGraph (Agentic Workflow)"]
        GraphPipe --> G1["Node 1: Guardrail & FAQ Check"]
        G1 -->|"Khớp FAQ / Cấm"| G_Direct["Trả lời trực tiếp (End)"]
        G1 -->|"Hợp lệ"| G2["Node 2: Document Retriever"]
        G2 --> G3["Node 3: Document Relevance Grader"]
        G3 -->|"Chưa khớp & Lần 1"| G4["Node 4: Query Rewriter (Loop)"]
        G4 --> G2
        G3 -->|"Đạt chuẩn"| G5["Node 5: Answer Generator"]
    end

    N3 --> Output(["Phản hồi kết quả + Nguồn trích dẫn"])
    G_Direct --> Output
    G5 --> Output
```

---

## 2. LangChain và LangGraph Hoạt Động Như Thế Nào Trong TDnook?

### 2.1. Vai trò của LangChain (`langchain-core`)
- Trong dự án này, hệ thống **không** sử dụng toàn bộ bộ thư viện cồng kềnh của LangChain cũ (nhằm tránh bloatware và làm chậm quá trình khởi động).
- Chúng ta chỉ tích hợp `langchain-core` để làm nền tảng chuẩn hóa dữ liệu:
  - Cung cấp các cấu trúc interface chuẩn (Messages, Document, Runnable primitives).
  - Đóng vai trò là module phụ trợ cho LangGraph.

### 2.2. Vai trò của LangGraph (`langgraph`)
LangGraph là framework xây dựng các ứng dụng LLM có trạng thái (**Stateful**) và đa bước (**Multi-Actor / Multi-Step**) dưới dạng đồ thị có hướng (Directed Graph), bao gồm:
1. **State (Trạng thái trung tâm)**: Đối tượng lưu trữ toàn bộ thông tin luồng xử lý (`RAGGraphState`). Mỗi Node khi chạy sẽ đọc State hiện tại và trả về bản cập nhật cho State.
2. **Nodes (Các nút xử lý)**: Các hàm Python đóng vai trò là tác tử thực thi một nhiệm vụ cụ thể (Kiểm tra quy định, Tìm kiếm, Đánh giá, Viết lại câu hỏi, Sinh câu trả lời).
3. **Edges & Conditional Edges (Cạnh điều hướng)**: 
   - *Cạnh cố định (Normal Edge)*: Đi thẳng từ Node này sang Node kia (ví dụ: `retrieve_node -> grade_node`).
   - *Cạnh có điều kiện (Conditional Edge)*: Dựa trên dữ liệu trong State để rẽ nhánh hoặc tạo vòng lặp (Feedback Loop).

---

## 3. Sơ Đồ Chi Tiết Luồng Xử Lý LangGraph (StateGraph)

Dưới đây là sơ đồ chi tiết từng trạng thái và nhánh rẽ được cài đặt trong file [app/rag/graph_pipeline.py](file:///Volumes/TanDao/RAG/TDnook/app/rag/graph_pipeline.py):

```mermaid
flowchart TD
    Start([Bắt đầu: Input Query]) --> Node1["Node 1: guardrail_node\n(Kiểm tra an toàn & FAQ định sẵn)"]

    Node1 --> Cond1{"route_after_guardrail\n(Có kích hoạt FAQ/Chặn?)"}
    Cond1 -- "Có (direct_response)" --> EndNode([Kết thúc & Trả kết quả])
    Cond1 -- "Không (need_retrieval)" --> Node2["Node 2: retrieve_node\n(Tra cứu ChromaDB lấy Top-K Chunks)"]

    Node2 --> Node3["Node 3: grade_node\n(Đánh giá độ liên quan của Context)"]

    Node3 --> Cond2{"route_after_grading\n(Tài liệu có đạt yêu cầu?)"}
    Cond2 -- "Đạt chuẩn / Có file User" --> Node5["Node 5: generate_node\n(LLM sinh câu trả lời + Trích dẫn)"]
    Cond2 -- "Chưa đạt & Thử lại < 1" --> Node4["Node 4: rewrite_query_node\n(Tối ưu hóa câu truy vấn)"]

    Node4 -- "Feedback Loop: Tra cứu lại" --> Node2

    Node5 --> EndNode
```

---

## 4. Chi Tiết Nghiệp Vụ Từng Node Trong LangGraph

### 4.1. Cấu trúc State trung tâm (`RAGGraphState`)
Trạng thái được định nghĩa trong [app/rag/graph_pipeline.py](file:///Volumes/TanDao/RAG/TDnook/app/rag/graph_pipeline.py):

```python
class RAGGraphState(TypedDict):
    query: str                  # Câu truy vấn hiện tại (có thể bị rewrite)
    original_query: str         # Câu hỏi gốc ban đầu của người dùng
    filename: Optional[str]     # Bộ lọc theo tên tệp (nếu có)
    user_document_text: str     # Văn bản tài liệu người dùng đính kèm theo phiên
    user_document_name: str     # Tên tài liệu đính kèm
    documents: List[dict]       # Danh sách các đoạn văn bản (chunks) lấy từ ChromaDB
    answer: str                 # Câu trả lời cuối cùng
    sources: List[dict]         # Nguồn trích dẫn (Tên file, trang/sheet)
    steps: List[str]            # Lịch sử các bước thực thi (Execution Trace)
    status: str                 # Trạng thái hiện tại của luồng
    rewrite_count: int          # Số lần đã viết lại câu truy vấn (chống lặp vô tận)
    is_relevant: bool           # Đánh giá tài liệu có liên quan hay không
```

---

### 4.2. Nghiệp vụ chi tiết của 5 Nodes

#### Node 1: `guardrail_and_faq_node`
- **Mục đích**: Bảo vệ hệ thống khỏi prompt injection, từ khóa độc hại, đồng thời cung cấp câu trả lời tức thì (zero-latency) cho các câu hỏi phổ biến.
- **Nghiệp vụ**:
  1. Đọc danh sách `forbidden_keywords` từ Business Rules. Nếu phát hiện vi phạm $\to$ Từ chối ngay lập tức.
  2. Quét từ khóa trong `direct_faq` (ví dụ: *"hotline"*, *"giờ làm việc"*). Nếu khớp $\to$ Trả lời ngay câu trả lời mẫu mà không cần tốn chi phí gọi LLM.
  3. Cập nhật `steps`: Ghi nhận đã kiểm tra an toàn.

#### Node 2: `retrieve_node` (Tra cứu Vector Đa Ngôn Ngữ Động)
- **Mục đích**: Thu thập các đoạn văn bản liên quan nhất từ cơ sở dữ liệu Vector ChromaDB, giải quyết bài toán tài liệu tiếng Anh nhưng người dùng hỏi tiếng Việt (hoặc ngôn ngữ khác).
- **Nghiệp vụ**:
  1. **Dynamic Cross-Lingual Translation**: Thay vì dùng từ điển mapping từ khóa tĩnh cố định (dễ lỗi thời, không linh hoạt), hệ thống sử dụng chính Local LLM (`MultilingualTranslator.translate_to_english`) để chuyển ngữ động câu hỏi của người dùng (bất kể ngôn ngữ nào: Việt, Nhật, Pháp...) thành 3-6 từ khóa tìm kiếm tiếng Anh chuẩn.
  2. **Tối ưu hiệu năng bằng LRU Cache**: Kết quả dịch truy vấn được lưu đệm trong bộ nhớ RAM (`@lru_cache(maxsize=1024)`), giúp các câu truy vấn lặp lại trả về trong **0ms** mà không tốn tài nguyên gọi lại LLM.
  3. **Truy vấn Vector**: Thực hiện tìm kiếm tương đồng trên ChromaDB với cả câu truy vấn gốc và từ khóa tiếng Anh đã trích xuất, đảm bảo khớp ngữ nghĩa 100% với các tài liệu CV hoặc báo cáo tiếng Anh.
  4. Cập nhật `documents` trong State.

#### Node 3: `grade_documents_node` (Thẩm định chất lượng)
- **Mục đích**: Kiểm tra xem các đoạn tài liệu thu được có thực sự cung cấp ngữ cảnh giải đáp được câu hỏi không (tránh hallucination do tài liệu rác).
- **Nghiệp vụ**:
  1. Nếu người dùng có đính kèm file trong phiên (`user_document_text`) $\to$ Đánh giá: **HỢP LỆ**.
  2. Nếu tìm thấy chunks từ ChromaDB có khoảng cách ngữ nghĩa (semantic distance) đạt ngưỡng tin cậy $\to$ Đánh giá: **HỢP LỆ**.
  3. Nếu không có tài liệu nào phù hợp và chưa từng viết lại câu hỏi (`rewrite_count < 1`) $\to$ Đánh giá: **CHƯA ĐẠT** $\to$ Kích hoạt rẽ nhánh sang `rewrite_query_node`.

#### Node 4: `rewrite_query_node` (Tự sửa lỗi truy vấn bằng AI)
- **Mục đích**: Chuyển đổi câu hỏi giao tiếp tự nhiên của người dùng thành câu truy vấn mang tính tìm kiếm từ khóa cao hơn để tăng tỷ lệ tìm kiếm chính xác (Recall Rate).
- **Nghiệp vụ**:
  1. Tận dụng Local LLM chuyển đổi linh hoạt câu hỏi sang từ khóa tìm kiếm chuyên sâu bằng tiếng Anh (ví dụ: *"Bạn có biết anh này làm dự án gì không?"* $\to$ *"projects architecture implementation engineering accomplishments"*).
  2. Hoàn toàn không phụ thuộc regex hay bảng từ điển set cứng.
  3. Tăng biến đếm `rewrite_count += 1`.
  4. Nối cạnh quay ngược lại `retrieve_node` để tìm kiếm lần 2.

#### Node 5: `generate_node` (Sinh câu trả lời & Thi hành Strict Mode)
- **Mục đích**: Dùng LLM tổng hợp câu trả lời chính xác, trích dẫn nguồn cụ thể.
- **Nghiệp vụ**:
  1. Kiểm tra chính sách **Strict Mode**: Nếu bật Strict Mode mà toàn bộ tài liệu không có thông tin $\to$ Trả về thông báo từ chối lịch sự theo quy định doanh nghiệp (không bịa đặt).
  2. Ráp ngữ cảnh vào System Prompt: Tự động tuân thủ ngôn ngữ của người dùng (Việt, Anh, Pháp, v.v.).
  3. Gọi mô hình LLM in-process (`mlx-lm` trên Apple Silicon Metal hoặc `llama-cpp-python`).
  4. Trích xuất danh sách nguồn duy nhất (file name, page number).

---

## 5. Cơ Chế Nút Gạt Chuyển Đổi (Toggle Switch ON / OFF)

Hệ thống cho phép người dùng và quản trị viên bật/tắt động cơ LangGraph bằng **Nút gạt (Toggle Switch Button)** đơn giản và trực quan:

- **Bật (ON)**: Kích hoạt động cơ **LangGraph Agentic RAG** (luồng đồ thị đa bước, tự động đánh giá và sửa lỗi truy vấn).
- **Tắt (OFF)**: Sử dụng động cơ **Native High-Performance RAG** (xử lý trực tiếp 1 bước, tối ưu độ trễ thấp nhất).

Cơ chế phân quyền ưu tiên:

```mermaid
graph LR
    UserToggle["Nút gạt User Sidebar (ON/OFF)"] --> Router["Pipeline Router (app/rag/pipeline.py)"]
    AdminToggle["Nút gạt Admin Rules (ON/OFF)"] --> Router
    ReqPayload["API Payload (rag_mode)"] --> Router
    Router --> ModeChoice{"Kiểm tra trạng thái"}
    ModeChoice -->|ON / langgraph| ExecLangGraph["Chạy LangGraph StateGraph"]
    ModeChoice -->|OFF / native| ExecNative["Chạy Native High-Performance"]
```

1. **Giao diện Người dùng cuối (End-User Sidebar)**:
   - Tên tính năng ngắn gọn (2-3 chữ), tập trung vào công dụng trực tiếp: **"Phân tích sâu"** (Deep Analysis), kèm phụ đề: *"Tự đối chiếu và sửa lỗi"*.
   - Người dùng không cần biết chi tiết kỹ thuật framework (LangGraph / StateGraph) mà chỉ cần hiểu: bật để phân tích đa bước, đối chiếu kỹ; tắt để tra cứu siêu tốc 1 bước. Trạng thái được lưu trong `localStorage`.
2. **Bảng Quản trị (Admin Business Rules)**:
   - Tên kỹ thuật minh bạch, chính xác: **"Động Cơ Agentic Workflow (LangGraph)"**, kèm mô tả: *"Bật để hệ thống mặc định chạy quy trình StateGraph tự thẩm định tài liệu; Tắt để dùng Native RAG siêu tốc 1 bước."*
   - Cung cấp toàn quyền quản trị cho đội ngũ kỹ thuật cấu hình hành vi toàn hệ thống (lưu trong `data/business_rules.json`).
3. **Phần hiển thị kết quả (Nhật ký xử lý)**:
   - Đặt tên trực quan: **"Các bước phân tích (X bước)"** (Analysis Steps), thẻ đánh dấu nguồn bot hiển thị nhãn **"Phân tích sâu"** hoặc **"Tiêu chuẩn"**, hoàn toàn loại bỏ icon/emoji thừa, hòa hợp với phong cách Minimalist Paper của TDnook.

---

### 5.1. Cơ Chế Dynamic Node Setup Cho Admin (Đồ Thị Bypass Động)

Thay vì cố định toàn bộ các bước, Admin có toàn quyền bật/tắt hoặc tinh chỉnh tham số của từng Node trong bảng điều khiển Quản trị (`agentic_nodes` trong [data/business_rules.json](file:///Volumes/TanDao/RAG/TDnook/data/business_rules.json)):

```mermaid
graph TD
    Start([User Query]) --> CheckG{"Admin bật Guardrail?"}
    CheckG -- "Bật (ON)" --> G1["Node 1: Guardrail & FAQ Check"]
    CheckG -- "Tắt (OFF) - Bypass" --> CheckT{"Admin bật Dịch AI?"}
    G1 --> CheckT

    CheckT -- "Bật (ON)" --> T1["Dịch AI sang tiếng Anh"]
    CheckT -- "Tắt (OFF) - Bypass" --> R1["Node 2: Vector Retriever"]
    T1 --> R1

    R1 --> CheckGr{"Admin bật Document Grader?"}
    CheckGr -- "Bật (ON)" --> G3["Node 3: Document Grader"]
    CheckGr -- "Tắt (OFF) - Bypass" --> G5["Node 5: Generator"]

    G3 --> CheckRw{"Tài liệu kém & Admin bật Rewriter?"}
    CheckRw -- "Bật (ON) & Còn lượt" --> G4["Node 4: Query Rewriter (Loop)"]
    G4 --> R1
    CheckRw -- "Tắt (OFF) hoặc Đạt chuẩn" --> G5

    G5 --> EndNode([Trả kết quả + Traces])
```

#### Bảng cấu hình chi tiết cho Admin:
| Thuộc tính | Kiểu dữ liệu | Mặc định | Ý nghĩa & Hành vi khi thay đổi |
| :--- | :--- | :--- | :--- |
| `enable_guardrail_faq` | boolean | `true` | Bật/tắt kiểm tra từ khóa cấm và FAQ mẫu. Nếu tắt $\to$ Bỏ qua bước kiểm tra an toàn, đi thẳng vào tìm kiếm. |
| `enable_ai_translation` | boolean | `true` | Bật/tắt quy đổi đa ngôn ngữ sang tiếng Anh bằng LLM. Nếu tắt $\to$ Tra cứu trực tiếp bằng câu hỏi gốc của user. |
| `enable_document_grader` | boolean | `true` | Bật/tắt bước thẩm định độ tương đồng vector. Nếu tắt $\to$ Chuyển thẳng chunks thu được sang bước sinh câu trả lời. |
| `enable_query_rewriter` | boolean | `true` | Bật/tắt vòng lặp sửa lỗi truy vấn (Feedback Loop). Nếu tắt $\to$ Không bao giờ lặp lại bước tìm kiếm. |
| `relevance_distance_threshold` | float | `1.25` | Ngưỡng khoảng cách ngữ nghĩa (0.8 - 1.8). Nhỏ hơn = khắt khe hơn; lớn hơn = nới lỏng hơn. |
| `max_rewrite_retries` | integer | `1` | Số lần thử lại tối đa (0 = tắt loop, 1 = cân bằng tốc độ, 2 = phân tích chuyên sâu). |

---

## 6. Bảng So Sánh Hai Động Cơ (Native vs LangGraph)

| Tiêu chí | 🚀 Native RAG Engine | 🧠 LangGraph Agentic Engine |
| :--- | :--- | :--- |
| **Kiến trúc** | Tuyến tính 1 lượt (Procedural pipeline) | Đồ thị trạng thái tuần hoàn (Cyclic StateGraph) |
| **Số bước gọi LLM** | Cố định 1 lần duy nhất | 1 đến 2 lần (kèm chu trình Self-Correction) |
| **Tốc độ phản hồi** | Cực nhanh (100ms - 2s tùy model) | Trung bình (1.5s - 5s tùy số node thực thi) |
| **Khả năng tự sửa lỗi** | Không (Tìm sao dùng vậy) | Có (Tự chấm điểm và viết lại câu truy vấn) |
| **Phù hợp với** | Thiết bị phần cứng giới hạn, đọc sách nhanh, tra cứu trực diện | Báo cáo tài chính phức tạp, dossier phân tích, học tập workflow |
| **Mức độ trừu tượng** | Code thuần Python, trực tiếp, dễ bảo trì | Framework Agentic, chuẩn hóa State Machine |

---

## 7. Ví Dụ Nghiệp Vụ Thực Tế: Phân Tích Báo Cáo Tài Chính

Dữ liệu mẫu đã được nạp sẵn tại [data/documents/bao_cao_tai_chinh_q4_2024.txt](file:///Volumes/TanDao/RAG/TDnook/data/documents/bao_cao_tai_chinh_q4_2024.txt):

### Kịch bản tra cứu qua LangGraph:
- **Người dùng hỏi**: *"Cho mình hỏi doanh thu thuần và lợi nhuận sau thuế năm 2024 của công ty đạt bao nhiêu?"*
- **Hành trình StateGraph**:
  1. `guardrail_node`: Câu hỏi an toàn, không vi phạm từ khóa cấm $\to$ Tiếp tục.
  2. `retrieve_node`: Tìm kiếm vector trên ChromaDB với câu hỏi gốc.
  3. `grade_node`: Chấm điểm thấy 5 chunks chứa đầy đủ số liệu tài chính $\to$ Đánh giá HỢP LỆ.
  4. `generate_node`: LLM đọc ngữ cảnh, phát hiện:
     - Doanh thu thuần 2024 = 14.280 tỷ đồng.
     - Lợi nhuận sau thuế 2024 = 2.191,2 tỷ đồng.
  5. **Trả kết quả**: Kèm nguồn `bao_cao_tai_chinh_q4_2024.txt (Trang 1)` và toàn bộ trace 5 bước.
