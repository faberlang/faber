//! Canonical Latin keyword identities, ownership metadata, and lookup indexes.
//!
//! This registry describes token-bearing and tokenless spellings for scanner,
//! parser, diagnostic, and reader-pack consumers. Forward lookup accepts exact
//! Latin keys, not arbitrary translated source text: pack lookup and identifier
//! NFKC normalization happen before registry lookup in their owning layers.
//! Scanning emits identifiers, not reserved keyword tokens; the parser uses a
//! row's token identity or Latin key to claim it in a grammar slot.
//!
//! Each spelling is intended to have one row. Token-bearing rows use unit
//! `TokenKind` variants so a discriminant can index identity without payload
//! comparison. Multiple spellings can share an identity; the last declaration
//! wins reverse lookup, so the canonical row must follow a shared-identity
//! alias. Alias metadata alone does not redirect a distinct token identity.
//! Registry tests check spelling uniqueness and token round trips.
//!
//! Owner lists describe contextual slots rather than global reservations.
//! Keyword groups declare families for downstream reader-pack completeness
//! checks; local validation checks only nonempty groups and known member keys.
//! Missing lookups return `None`, group problems return data, and no diagnostics
//! are emitted here. Lazily initialized, process-wide read-only indexes allocate
//! once with `OnceLock`; there is no file loading, process launch, or symbol table.
//! Pack loading and localization policy live in `radix-semantic::locale`;
//! grammar claiming and name-slot checks live in `radix-parser`.

use std::mem;
use std::sync::OnceLock;

use handroll::FxHashMap;

use super::token::TokenKind;

/// Non-Latin installed pack spellings of the annotation attachment word `functio`.
/// Kept separate from canonical registry lookup so these words are not globally claimed.
pub const FOREIGN_ANNOTATION_FUNCTIO_SURFACES: &[&str] = &[
    "fn",
    "funktion",
    "función",
    "fonction",
    "função",
    "دالة",
    "ฟังก์ชัน",
    "функция",
    "फलन",
    "函式",
    "函数",
    "hàm",
];

/// Recognize an installed foreign attachment-target spelling without claiming it globally.
#[must_use]
pub fn lookup_foreign_annotation_surface(word: &str) -> Option<KeywordId> {
    FOREIGN_ANNOTATION_FUNCTIO_SURFACES
        .contains(&word)
        .then_some(KeywordId::Functio)
}

/// Translated installed-pack surfaces for keyword-backed annotation field keys.
/// Kept out of general keyword claiming: these only diagnose foreign field spellings.
pub const FOREIGN_ANNOTATION_FIELD_SURFACES: &[(&str, KeywordId)] = &[
    ("beschreibung", KeywordId::Descriptio),
    ("carril", KeywordId::Lane),
    ("coalesce", KeywordId::Vel),
    ("coalescer", KeywordId::Vel),
    ("coalesça", KeywordId::Vel),
    ("corto", KeywordId::Brevis),
    ("court", KeywordId::Brevis),
    ("curto", KeywordId::Brevis),
    ("còn_lại", KeywordId::Ceteri),
    ("descripción", KeywordId::Descriptio),
    ("description", KeywordId::Descriptio),
    ("descrição", KeywordId::Descriptio),
    ("dài", KeywordId::Longum),
    ("global", KeywordId::Ubique),
    ("hoặc_nếu_rỗng", KeywordId::Vel),
    ("kiểu_tên", KeywordId::Typus),
    ("kurz", KeywordId::Brevis),
    ("lang", KeywordId::Longum),
    ("largo", KeywordId::Longum),
    ("long", KeywordId::Longum),
    ("longo", KeywordId::Longum),
    ("làn", KeywordId::Lane),
    ("mô_tả", KeywordId::Descriptio),
    ("name", KeywordId::Nomen),
    ("ngắn", KeywordId::Brevis),
    ("nom", KeywordId::Nomen),
    ("nombre", KeywordId::Nomen),
    ("nome", KeywordId::Nomen),
    ("raia", KeywordId::Lane),
    ("rest", KeywordId::Ceteri),
    ("reste", KeywordId::Ceteri),
    ("resto", KeywordId::Ceteri),
    ("short", KeywordId::Brevis),
    ("sonstwert", KeywordId::Vel),
    ("spur", KeywordId::Lane),
    ("suplir", KeywordId::Vel),
    ("tipo", KeywordId::Typus),
    ("toàn_cục", KeywordId::Ubique),
    ("type", KeywordId::Typus),
    ("typenalias", KeywordId::Typus),
    ("tên", KeywordId::Nomen),
    ("voie", KeywordId::Lane),
    ("глобальный", KeywordId::Ubique),
    ("длинный", KeywordId::Longum),
    ("имя", KeywordId::Nomen),
    ("краткий", KeywordId::Brevis),
    ("либо", KeywordId::Vel),
    ("описание", KeywordId::Descriptio),
    ("остаток", KeywordId::Ceteri),
    ("полоса", KeywordId::Lane),
    ("тип", KeywordId::Typus),
    ("اسم", KeywordId::Nomen),
    ("باقي", KeywordId::Ceteri),
    ("عمومي", KeywordId::Ubique),
    ("عوض", KeywordId::Vel),
    ("مختصر", KeywordId::Brevis),
    ("مسار", KeywordId::Lane),
    ("مفصل", KeywordId::Longum),
    ("نمط", KeywordId::Typus),
    ("وصف", KeywordId::Descriptio),
    ("डिफ़ॉल्ट", KeywordId::Vel),
    ("नाम", KeywordId::Nomen),
    ("प्रकार", KeywordId::Typus),
    ("बाकी", KeywordId::Ceteri),
    ("लेन", KeywordId::Lane),
    ("विवरण", KeywordId::Descriptio),
    ("विस्तृत", KeywordId::Longum),
    ("वैश्विक", KeywordId::Ubique),
    ("संक्षिप्त", KeywordId::Brevis),
    ("คำอธิบาย", KeywordId::Descriptio),
    ("ชนิดนามแฝง", KeywordId::Typus),
    ("ชื่อ", KeywordId::Nomen),
    ("ที่เหลือ", KeywordId::Ceteri),
    ("ยาว", KeywordId::Longum),
    ("สั้น", KeywordId::Brevis),
    ("หรือว่าง", KeywordId::Vel),
    ("เลน", KeywordId::Lane),
    ("โกลบอล", KeywordId::Ubique),
    ("兜底", KeywordId::Vel),
    ("全局", KeywordId::Ubique),
    ("其余", KeywordId::Ceteri),
    ("其餘", KeywordId::Ceteri),
    ("名称", KeywordId::Nomen),
    ("名稱", KeywordId::Nomen),
    ("型別", KeywordId::Typus),
    ("或取", KeywordId::Vel),
    ("描述", KeywordId::Descriptio),
    ("简", KeywordId::Brevis),
    ("簡", KeywordId::Brevis),
    ("类型", KeywordId::Typus),
    ("詳", KeywordId::Longum),
    ("详", KeywordId::Longum),
    ("車道", KeywordId::Lane),
    ("车道", KeywordId::Lane),
];

/// Resolve a foreign field spelling without claiming it in other grammar positions.
#[must_use]
pub fn lookup_foreign_annotation_field_surface(word: &str) -> Option<KeywordId> {
    FOREIGN_ANNOTATION_FIELD_SURFACES
        .iter()
        .find_map(|&(surface, id)| (surface == word).then_some(id))
}

/// Translated installed-pack annotation family spellings, used only in annotation slots.
pub const FOREIGN_ANNOTATION_FAMILY_SURFACES: &[(&str, KeywordId)] = &[
    ("JSON", KeywordId::Json),
    ("anmerkung", KeywordId::Annotatio),
    ("annotation", KeywordId::Annotatio),
    ("anotación", KeywordId::Annotatio),
    ("anotação", KeywordId::Annotatio),
    ("answer", KeywordId::Responsum),
    ("antwort", KeywordId::Responsum),
    ("appeler", KeywordId::Ad),
    ("aufruf", KeywordId::Ad),
    ("befehl", KeywordId::Imperium),
    ("befehle", KeywordId::Imperia),
    ("bench", KeywordId::Metior),
    ("beschreibung", KeywordId::Descriptio),
    ("bảo_vệ", KeywordId::Protecta),
    ("bỏ_qua", KeywordId::Omitte),
    ("call", KeywordId::Ad),
    ("chame", KeywordId::Ad),
    ("chuyển_đổi", KeywordId::Conversio),
    ("chú_thích", KeywordId::Annotatio),
    ("chỉ", KeywordId::Solum),
    ("comando", KeywordId::Imperium),
    ("comandos", KeywordId::Imperia),
    ("command", KeywordId::Imperium),
    ("commande", KeywordId::Imperium),
    ("commandes", KeywordId::Imperia),
    ("commands", KeywordId::Imperia),
    ("compartido", KeywordId::Commune),
    ("compartilhado", KeywordId::Commune),
    ("con_trỏ", KeywordId::Cursor),
    ("conversion", KeywordId::Conversio),
    ("conversión", KeywordId::Conversio),
    ("conversão", KeywordId::Conversio),
    ("curseur", KeywordId::Cursor),
    ("các_lệnh", KeywordId::Imperia),
    ("công_khai", KeywordId::Publica),
    ("deprecated", KeywordId::Obsoletum),
    ("descripción", KeywordId::Descriptio),
    ("description", KeywordId::Descriptio),
    ("descrição", KeywordId::Descriptio),
    ("dùng_chung", KeywordId::Commune),
    ("etiqueta", KeywordId::Tag),
    ("experimental", KeywordId::Nondum),
    ("futur", KeywordId::Futura),
    ("future", KeywordId::Futura),
    ("futuro", KeywordId::Futura),
    ("geschützt", KeywordId::Protecta),
    ("geteilt", KeywordId::Commune),
    ("gọi", KeywordId::Ad),
    ("hạt_nhân", KeywordId::Nucleum),
    ("ignorer", KeywordId::Omitte),
    ("inestable", KeywordId::Nondum),
    ("instabil", KeywordId::Nondum),
    ("instable", KeywordId::Nondum),
    ("intern", KeywordId::Interna),
    ("internal", KeywordId::Interna),
    ("interne", KeywordId::Interna),
    ("interno", KeywordId::Interna),
    ("kern", KeywordId::Nucleum),
    ("kernel", KeywordId::Nucleum),
    ("không_ổn_định", KeywordId::Nondum),
    ("llamar", KeywordId::Ad),
    ("lệnh", KeywordId::Imperium),
    ("lỗi_thời", KeywordId::Obsoletum),
    ("marke", KeywordId::Tag),
    ("medir", KeywordId::Metior),
    ("messen", KeywordId::Metior),
    ("mesurer", KeywordId::Metior),
    ("meça", KeywordId::Metior),
    ("mô_tả", KeywordId::Descriptio),
    ("name", KeywordId::Nomen),
    ("nhãn", KeywordId::Tag),
    ("nom", KeywordId::Nomen),
    ("nombre", KeywordId::Nomen),
    ("nome", KeywordId::Nomen),
    ("noyau", KeywordId::Nucleum),
    ("nur", KeywordId::Solum),
    ("núcleo", KeywordId::Nucleum),
    ("nội_bộ", KeywordId::Interna),
    ("obsoleto", KeywordId::Obsoletum),
    ("obsolète", KeywordId::Obsoletum),
    ("omitir", KeywordId::Omitte),
    ("only", KeywordId::Solum),
    ("opción", KeywordId::Optio),
    ("operand", KeywordId::Operandus),
    ("operando", KeywordId::Operandus),
    ("option", KeywordId::Optio),
    ("opção", KeywordId::Optio),
    ("opérande", KeywordId::Operandus),
    ("partagé", KeywordId::Commune),
    ("phiên_bản", KeywordId::Versio),
    ("privado", KeywordId::Privata),
    ("privat", KeywordId::Privata),
    ("private", KeywordId::Privata),
    ("privé", KeywordId::Privata),
    ("protected", KeywordId::Protecta),
    ("protegido", KeywordId::Protecta),
    ("protégé", KeywordId::Protecta),
    ("public", KeywordId::Publica),
    ("pule", KeywordId::Omitte),
    ("pur", KeywordId::Purus),
    ("pure", KeywordId::Purus),
    ("puro", KeywordId::Purus),
    ("público", KeywordId::Publica),
    ("rein", KeywordId::Purus),
    ("rename", KeywordId::Verte),
    ("renombrar", KeywordId::Verte),
    ("renomeie", KeywordId::Verte),
    ("renommer", KeywordId::Verte),
    ("responda", KeywordId::Responsum),
    ("responder", KeywordId::Responsum),
    ("riêng_tư", KeywordId::Privata),
    ("répondre", KeywordId::Responsum),
    ("seul", KeywordId::Solum),
    ("shared", KeywordId::Commune),
    ("skip", KeywordId::Omitte),
    ("solo", KeywordId::Solum),
    ("somente", KeywordId::Solum),
    ("thuần", KeywordId::Purus),
    ("toán_hạng", KeywordId::Operandus),
    ("trả_lời", KeywordId::Responsum),
    ("tên", KeywordId::Nomen),
    ("tùy_chọn", KeywordId::Optio),
    ("tương_lai", KeywordId::Futura),
    ("umbenennen", KeywordId::Verte),
    ("umwandlung", KeywordId::Conversio),
    ("unstable", KeywordId::Nondum),
    ("veraltet", KeywordId::Obsoletum),
    ("version", KeywordId::Versio),
    ("versión", KeywordId::Versio),
    ("versão", KeywordId::Versio),
    ("zukunft", KeywordId::Futura),
    ("étiquette", KeywordId::Tag),
    ("öffentlich", KeywordId::Publica),
    ("überspringe", KeywordId::Omitte),
    ("đo_lường", KeywordId::Metior),
    ("đổi_tên", KeywordId::Verte),
    ("аннотация", KeywordId::Annotatio),
    ("будущее", KeywordId::Futura),
    ("версия", KeywordId::Versio),
    ("внутренний", KeywordId::Interna),
    ("вызов", KeywordId::Ad),
    ("замер", KeywordId::Metior),
    ("защищенный", KeywordId::Protecta),
    ("имя", KeywordId::Nomen),
    ("команда", KeywordId::Imperium),
    ("команды", KeywordId::Imperia),
    ("консоль", KeywordId::Cli),
    ("курсор", KeywordId::Cursor),
    ("метка", KeywordId::Tag),
    ("нестабильный", KeywordId::Nondum),
    ("общий", KeywordId::Commune),
    ("операнд", KeywordId::Operandus),
    ("описание", KeywordId::Descriptio),
    ("опция", KeywordId::Optio),
    ("ответ", KeywordId::Responsum),
    ("переименуй", KeywordId::Verte),
    ("преобразование", KeywordId::Conversio),
    ("приватный", KeywordId::Privata),
    ("пропусти", KeywordId::Omitte),
    ("публичный", KeywordId::Publica),
    ("радикс", KeywordId::Radix),
    ("только", KeywordId::Solum),
    ("устарело", KeywordId::Obsoletum),
    ("фабер", KeywordId::Faber),
    ("джейсон", KeywordId::Json),
    ("чистый", KeywordId::Purus),
    ("ядро", KeywordId::Nucleum),
    ("أجب", KeywordId::Responsum),
    ("أمر", KeywordId::Imperium),
    ("أهمل", KeywordId::Omitte),
    ("أوامر", KeywordId::Imperia),
    ("إصدار", KeywordId::Versio),
    ("إعادة_تسمية", KeywordId::Verte),
    ("اتصل", KeywordId::Ad),
    ("اسم", KeywordId::Nomen),
    ("تحويل", KeywordId::Conversio),
    ("تعليق_توضيحي", KeywordId::Annotatio),
    ("خاص", KeywordId::Privata),
    ("خيار", KeywordId::Optio),
    ("داخلي", KeywordId::Interna),
    ("عام", KeywordId::Publica),
    ("غير_مستقر", KeywordId::Nondum),
    ("فقط", KeywordId::Solum),
    ("قس", KeywordId::Metior),
    ("محمي", KeywordId::Protecta),
    ("مستقبل", KeywordId::Futura),
    ("مشترك", KeywordId::Commune),
    ("معامل", KeywordId::Operandus),
    ("مهجور", KeywordId::Obsoletum),
    ("جسون", KeywordId::Json),
    ("نقي", KeywordId::Purus),
    ("نواة", KeywordId::Nucleum),
    ("وسم", KeywordId::Tag),
    ("وصف", KeywordId::Descriptio),
    ("अप्रचलित", KeywordId::Obsoletum),
    ("अस्थिर", KeywordId::Nondum),
    ("आंतरिक", KeywordId::Interna),
    ("आदेश", KeywordId::Imperium),
    ("आदेश_सूची", KeywordId::Imperia),
    ("उत्तर", KeywordId::Responsum),
    ("ऑपरेंड", KeywordId::Operandus),
    ("कर्नेल", KeywordId::Nucleum),
    ("केवल", KeywordId::Solum),
    ("छोड़ो", KeywordId::Omitte),
    ("टीका", KeywordId::Annotatio),
    ("टैग", KeywordId::Tag),
    ("नाम", KeywordId::Nomen),
    ("नाम_बदलें", KeywordId::Verte),
    ("निजी", KeywordId::Privata),
    ("भविष्य", KeywordId::Futura),
    ("मापो", KeywordId::Metior),
    ("रूपांतरण", KeywordId::Conversio),
    ("विकल्प", KeywordId::Optio),
    ("विवरण", KeywordId::Descriptio),
    ("शुद्ध", KeywordId::Purus),
    ("संकेतक", KeywordId::Cursor),
    ("संरक्षित", KeywordId::Protecta),
    ("संस्करण", KeywordId::Versio),
    ("साझा", KeywordId::Commune),
    ("सार्वजनिक", KeywordId::Publica),
    ("सेवा", KeywordId::Ad),
    ("การแปลง", KeywordId::Conversio),
    ("คำสั่ง", KeywordId::Imperium),
    ("คำอธิบาย", KeywordId::Descriptio),
    ("คำอธิบายประกอบ", KeywordId::Annotatio),
    ("ชื่อ", KeywordId::Nomen),
    ("ชุดคำสั่ง", KeywordId::Imperia),
    ("ตอบ", KeywordId::Responsum),
    ("ตัวถูกดำเนินการ", KeywordId::Operandus),
    ("ตัวเลือก", KeywordId::Optio),
    ("ถึง", KeywordId::Ad),
    ("บริสุทธิ์", KeywordId::Purus),
    ("ป้องกัน", KeywordId::Protecta),
    ("ภายในองค์กร", KeywordId::Interna),
    ("ละเว้น", KeywordId::Omitte),
    ("วัด", KeywordId::Metior),
    ("สาธารณะ", KeywordId::Publica),
    ("ส่วนตัว", KeywordId::Privata),
    ("อนาคต", KeywordId::Futura),
    ("เคอร์เซอร์", KeywordId::Cursor),
    ("เคอร์เนล", KeywordId::Nucleum),
    ("เฉพาะ", KeywordId::Solum),
    ("เปลี่ยนชื่อ", KeywordId::Verte),
    ("เลิกใช้", KeywordId::Obsoletum),
    ("เวอร์ชัน", KeywordId::Versio),
    ("แท็ก", KeywordId::Tag),
    ("ใช้ร่วม", KeywordId::Commune),
    ("ไม่เสถียร", KeywordId::Nondum),
    ("不稳定", KeywordId::Nondum),
    ("不穩定", KeywordId::Nondum),
    ("仅", KeywordId::Solum),
    ("保护", KeywordId::Protecta),
    ("保護", KeywordId::Protecta),
    ("僅限", KeywordId::Solum),
    ("內核", KeywordId::Nucleum),
    ("內部", KeywordId::Interna),
    ("公开", KeywordId::Publica),
    ("公開", KeywordId::Publica),
    ("共享", KeywordId::Commune),
    ("内核", KeywordId::Nucleum),
    ("内部", KeywordId::Interna),
    ("名称", KeywordId::Nomen),
    ("名稱", KeywordId::Nomen),
    ("命令", KeywordId::Imperium),
    ("命令行", KeywordId::Cli),
    ("命令集", KeywordId::Imperia),
    ("已弃用", KeywordId::Obsoletum),
    ("已棄用", KeywordId::Obsoletum),
    ("应答", KeywordId::Responsum),
    ("應答", KeywordId::Responsum),
    ("描述", KeywordId::Descriptio),
    ("操作数", KeywordId::Operandus),
    ("操作數", KeywordId::Operandus),
    ("改名", KeywordId::Verte),
    ("未來", KeywordId::Futura),
    ("未来", KeywordId::Futura),
    ("标签", KeywordId::Tag),
    ("標籤", KeywordId::Tag),
    ("注解", KeywordId::Annotatio),
    ("測量", KeywordId::Metior),
    ("版本", KeywordId::Versio),
    ("略過", KeywordId::Omitte),
    ("私有", KeywordId::Privata),
    ("端點", KeywordId::Ad),
    ("純", KeywordId::Purus),
    ("纯", KeywordId::Purus),
    ("註解", KeywordId::Annotatio),
    ("计量", KeywordId::Metior),
    ("调用", KeywordId::Ad),
    ("跳过", KeywordId::Omitte),
    ("轉換", KeywordId::Conversio),
    ("转换", KeywordId::Conversio),
    ("迭代器", KeywordId::Cursor),
    ("选项", KeywordId::Optio),
    ("選項", KeywordId::Optio),
];

/// Resolve a foreign family spelling without claiming it as a general identifier.
#[must_use]
pub fn lookup_foreign_annotation_family_surface(word: &str) -> Option<KeywordId> {
    FOREIGN_ANNOTATION_FAMILY_SURFACES
        .iter()
        .find_map(|&(surface, id)| (surface == word).then_some(id))
}

/// Installed translated spellings of annotation keyword values, for contextual sealing.
pub const FOREIGN_ANNOTATION_VALUE_SURFACES: &[(&str, KeywordId)] = &[
    ("advertir", KeywordId::Mone),
    ("alerte", KeywordId::Mone),
    ("allow", KeywordId::Permitte),
    ("autoriser", KeywordId::Permitte),
    ("avertir", KeywordId::Mone),
    ("beschreibung", KeywordId::Descriptio),
    ("carril", KeywordId::Lane),
    ("cho_phép", KeywordId::Permitte),
    ("coalesce", KeywordId::Vel),
    ("coalescer", KeywordId::Vel),
    ("coalesça", KeywordId::Vel),
    ("corto", KeywordId::Brevis),
    ("court", KeywordId::Brevis),
    ("curto", KeywordId::Brevis),
    ("còn_lại", KeywordId::Ceteri),
    ("cảnh_báo", KeywordId::Mone),
    ("cấm", KeywordId::Nega),
    ("denegar", KeywordId::Nega),
    ("deny", KeywordId::Nega),
    ("deprecated", KeywordId::Obsoletum),
    ("descripción", KeywordId::Descriptio),
    ("description", KeywordId::Descriptio),
    ("descrição", KeywordId::Descriptio),
    ("dài", KeywordId::Longum),
    ("erlaube", KeywordId::Permitte),
    ("falsch", KeywordId::Falsum),
    ("false", KeywordId::Falsum),
    ("falso", KeywordId::Falsum),
    ("faux", KeywordId::Falsum),
    ("gelockert", KeywordId::Laxus),
    ("global", KeywordId::Ubique),
    ("hoặc_nếu_rỗng", KeywordId::Vel),
    ("inseguro", KeywordId::Intutus),
    ("interdire", KeywordId::Nega),
    ("không_an_toàn", KeywordId::Intutus),
    ("kiểu_tên", KeywordId::Typus),
    ("kurz", KeywordId::Brevis),
    ("lang", KeywordId::Longum),
    ("largo", KeywordId::Longum),
    ("long", KeywordId::Longum),
    ("longo", KeywordId::Longum),
    ("làn", KeywordId::Lane),
    ("lỗi_thời", KeywordId::Obsoletum),
    ("mô_tả", KeywordId::Descriptio),
    ("negue", KeywordId::Nega),
    ("ngắn", KeywordId::Brevis),
    ("nul", KeywordId::Nulla),
    ("null", KeywordId::Nulla),
    ("nulo", KeywordId::Nulla),
    ("nới_lỏng", KeywordId::Laxus),
    ("obsoleto", KeywordId::Obsoletum),
    ("obsolète", KeywordId::Obsoletum),
    ("permita", KeywordId::Permitte),
    ("permitir", KeywordId::Permitte),
    ("raia", KeywordId::Lane),
    ("relajado", KeywordId::Laxus),
    ("relaxado", KeywordId::Laxus),
    ("relaxed", KeywordId::Laxus),
    ("relâché", KeywordId::Laxus),
    ("rest", KeywordId::Ceteri),
    ("reste", KeywordId::Ceteri),
    ("resto", KeywordId::Ceteri),
    ("risqué", KeywordId::Intutus),
    ("sai", KeywordId::Falsum),
    ("short", KeywordId::Brevis),
    ("sonstwert", KeywordId::Vel),
    ("spur", KeywordId::Lane),
    ("suplir", KeywordId::Vel),
    ("tipo", KeywordId::Typus),
    ("toàn_cục", KeywordId::Ubique),
    ("true", KeywordId::Verum),
    ("type", KeywordId::Typus),
    ("typenalias", KeywordId::Typus),
    ("unsafe", KeywordId::Intutus),
    ("unsicher", KeywordId::Intutus),
    ("veraltet", KeywordId::Obsoletum),
    ("verbiete", KeywordId::Nega),
    ("verdadeiro", KeywordId::Verum),
    ("verdadero", KeywordId::Verum),
    ("voie", KeywordId::Lane),
    ("vrai", KeywordId::Verum),
    ("vắng", KeywordId::Nulla),
    ("wahr", KeywordId::Verum),
    ("warn", KeywordId::Mone),
    ("warne", KeywordId::Mone),
    ("đúng", KeywordId::Verum),
    ("глобальный", KeywordId::Ubique),
    ("длинный", KeywordId::Longum),
    ("запрети", KeywordId::Nega),
    ("истина", KeywordId::Verum),
    ("краткий", KeywordId::Brevis),
    ("либо", KeywordId::Vel),
    ("ложь", KeywordId::Falsum),
    ("небезопасный", KeywordId::Intutus),
    ("нуль", KeywordId::Nulla),
    ("описание", KeywordId::Descriptio),
    ("ослабленный", KeywordId::Laxus),
    ("остаток", KeywordId::Ceteri),
    ("полоса", KeywordId::Lane),
    ("предупреди", KeywordId::Mone),
    ("разреши", KeywordId::Permitte),
    ("тип", KeywordId::Typus),
    ("устарело", KeywordId::Obsoletum),
    ("اسمح", KeywordId::Permitte),
    ("امنع", KeywordId::Nega),
    ("باقي", KeywordId::Ceteri),
    ("خطأ", KeywordId::Falsum),
    ("صواب", KeywordId::Verum),
    ("عمومي", KeywordId::Ubique),
    ("عوض", KeywordId::Vel),
    ("غائب", KeywordId::Nulla),
    ("غير_آمن", KeywordId::Intutus),
    ("مختصر", KeywordId::Brevis),
    ("مسار", KeywordId::Lane),
    ("مسترخ", KeywordId::Laxus),
    ("مفصل", KeywordId::Longum),
    ("مهجور", KeywordId::Obsoletum),
    ("نبه", KeywordId::Mone),
    ("نمط", KeywordId::Typus),
    ("وصف", KeywordId::Descriptio),
    ("अनुमति", KeywordId::Permitte),
    ("अप्रचलित", KeywordId::Obsoletum),
    ("अभाव", KeywordId::Nulla),
    ("असत्य", KeywordId::Falsum),
    ("असुरक्षित", KeywordId::Intutus),
    ("चेताओ", KeywordId::Mone),
    ("डिफ़ॉल्ट", KeywordId::Vel),
    ("निषेध", KeywordId::Nega),
    ("प्रकार", KeywordId::Typus),
    ("बाकी", KeywordId::Ceteri),
    ("लेन", KeywordId::Lane),
    ("विवरण", KeywordId::Descriptio),
    ("विस्तृत", KeywordId::Longum),
    ("वैश्विक", KeywordId::Ubique),
    ("शिथिल", KeywordId::Laxus),
    ("संक्षिप्त", KeywordId::Brevis),
    ("सत्य", KeywordId::Verum),
    ("ขาดหาย", KeywordId::Nulla),
    ("คำอธิบาย", KeywordId::Descriptio),
    ("จริง", KeywordId::Verum),
    ("ชนิดนามแฝง", KeywordId::Typus),
    ("ที่เหลือ", KeywordId::Ceteri),
    ("ผ่อนปรน", KeywordId::Laxus),
    ("ยาว", KeywordId::Longum),
    ("สั้น", KeywordId::Brevis),
    ("หรือว่าง", KeywordId::Vel),
    ("ห้าม", KeywordId::Nega),
    ("อนุญาต", KeywordId::Permitte),
    ("เตือน", KeywordId::Mone),
    ("เท็จ", KeywordId::Falsum),
    ("เลน", KeywordId::Lane),
    ("เลิกใช้", KeywordId::Obsoletum),
    ("โกลบอล", KeywordId::Ubique),
    ("ไม่ปลอดภัย", KeywordId::Intutus),
    ("不安全", KeywordId::Intutus),
    ("假", KeywordId::Falsum),
    ("允許", KeywordId::Permitte),
    ("允许", KeywordId::Permitte),
    ("兜底", KeywordId::Vel),
    ("全局", KeywordId::Ubique),
    ("其余", KeywordId::Ceteri),
    ("其餘", KeywordId::Ceteri),
    ("型別", KeywordId::Typus),
    ("宽松", KeywordId::Laxus),
    ("寬鬆", KeywordId::Laxus),
    ("已弃用", KeywordId::Obsoletum),
    ("已棄用", KeywordId::Obsoletum),
    ("或取", KeywordId::Vel),
    ("描述", KeywordId::Descriptio),
    ("真", KeywordId::Verum),
    ("禁止", KeywordId::Nega),
    ("简", KeywordId::Brevis),
    ("簡", KeywordId::Brevis),
    ("类型", KeywordId::Typus),
    ("缺失", KeywordId::Nulla),
    ("詳", KeywordId::Longum),
    ("警告", KeywordId::Mone),
    ("详", KeywordId::Longum),
    ("車道", KeywordId::Lane),
    ("车道", KeywordId::Lane),
];

/// Look up a translated value without reserving it in ordinary expressions.
#[must_use]
pub fn lookup_foreign_annotation_value_surface(word: &str) -> Option<KeywordId> {
    FOREIGN_ANNOTATION_VALUE_SURFACES
        .iter()
        .find_map(|&(surface, id)| (surface == word).then_some(id))
}

/// Ownership metadata for one registry spelling, not a scanner reservation.
///
/// Consumers must interpret this together with the row's identity and grammar
/// position. [`keyword_allowed_as_ident`] applies owner-list rules, except that
/// its four unrestricted name owners accept every registered token identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeywordScope {
    /// Parser slots permitted to claim this spelling; the slice lists owners, not priority.
    ///
    /// An empty slice permits no specialized owner in `keyword_allowed_as_ident`.
    Contextual(&'static [KeywordOwner]),

    /// Annotation-owned spelling; the identifier query admits the annotation-name owner.
    Annotation,

    /// Test-owned spelling; the identifier query admits only unrestricted name owners.
    TestOwned,

    /// Alias metadata whose `canonical` field names another Latin registry spelling.
    ///
    /// This does not redirect lookups or validate the destination. Shared token
    /// identities can resolve to the canonical row through reverse-index order;
    /// otherwise the identifier query admits only unrestricted name owners.
    Alias { canonical: &'static str },
}

/// Parser or tooling slot that can own a contextual keyword spelling.
///
/// The registry lists these slots without reserving words globally. For
/// [`keyword_allowed_as_ident`], `DeclarationName`, `ParameterName`,
/// `MemberIdentifier`, and `BindingTarget` are unrestricted name slots; other
/// owners require matching scope metadata. `TypeName` is deliberately restricted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeywordOwner {
    /// Entrypoint-level modifier or command metadata.
    EntryModifier,

    /// Function declaration modifier.
    FunctionModifier,

    /// Class-like `genus` header syntax.
    GenusHeader,

    /// Class-like `genus` member syntax.
    GenusMember,

    /// Rest binding in patterns or parameters.
    RestPattern,

    /// Spread expression syntax.
    SpreadExpression,

    /// Annotation name position.
    AnnotationName,

    /// Annotation argument or modifier position.
    AnnotationModifier,

    /// Member name position where keyword-looking words may be accepted.
    MemberIdentifier,

    /// Top-level declaration name (`implendum`, `genus`, `typus`, `ordo`, …).
    DeclarationName,

    /// Parameter or field name after the type expression.
    ParameterName,

    /// Binding target in `fixum`/`varia`/`sit` patterns and captures.
    BindingTarget,

    /// Import visibility surface.
    ImportVisibility,

    /// Field name inside a braced import record (`visibilitas = publica`).
    ///
    /// The record's other field names are the existing identities `ex`,
    /// `nomen`, `ut` and `omnia`; the parser resolves all five through the
    /// reader pack.
    ImportField,

    /// Type-parameter modifier surface.
    TypeParameter,

    /// Parameter passing mode.
    ParameterMode,

    /// Import or binding alias marker.
    AliasMarker,

    /// Kernel mode word in a kernel declaration head's signature slot, after
    /// the parameter list (`laxus` / `intutus` / `fragment`).
    KernelMode,

    /// Iteration mode keyword.
    IterationMode,

    /// Optional callable-posture spelling in a signature slot
    /// (`fiet` / `fiunt` / `flumen`).
    CallablePosture,

    /// Await/yield control-operation spelling in a statement or declaration slot
    /// (`figendum` / `variandum` / `reddet` / `exspecta`).
    ControlOperation,

    /// Type-name position in a type expression (`modulus<W>`, `iuncta<T, U>`).
    TypeName,

    /// Constructor-expression position (`iuncta<T, U> [a, b]`).
    Constructor,

    /// Output statement in statement-initial position
    /// (`scribe` / `vide` / `mone` / `nota`).
    ScribeStatement,

    /// Builtin call in expression-primary position
    /// (`lege` / `lineam` / `scriptum`).
    BuiltinCall,

    /// Literal value in expression or pattern position
    /// (`verum` / `falsum` / `nulla`).
    Literal,

    /// Logical or equality operator in expression position
    /// (`aut` / `et` / `non` / `est` / `vel`; `et` also separates
    /// arm-head patterns).
    Operator,

    /// Statement-initial declaration introducer
    /// (`functio` / `genus` / `ordo` / `implendum` / `typus` / `discretio` /
    /// `fixum` / `varia` / `sit`; `fixum`/`varia` also mark mutability in
    /// binding statements and pattern captures; `nucleum` introduces a kernel
    /// declaration when a declaration name follows).
    DeclarationIntroducer,

    /// Control-flow keyword in statement or expression position
    /// (`si` / `secus` / `sin` / `ergo` / `discerne` / `elige` / `dum` /
    /// `fac` / `casu` / `ceterum` / `rumpe` / `perge` / `redde`; `casu` also
    /// marks pattern guards).
    ControlFlow,

    /// Expression-introducing keyword in primary position
    /// (`ego` / `finge` / `clausura` / `praefixum`).
    ExpressionIntroducer,

    /// Range-related contextual keywords: step (`per`) and implied-zero
    /// range / scan-total bounds (`usque` / `ante`).
    RangeOperator,

    /// Retired membership-operator spelling in operator position
    /// (`intra` / `inter`, and every reader pack's spelling of them).
    ///
    /// The words stay recognized only so the parser can answer them with the
    /// migration diagnostic `membership_keyword_retired` (`∈` is the one
    /// spelling); elsewhere they are ordinary identifiers.
    RetiredMembership,

    /// Retired type-test operator words (`est` / `non`, and every reader pack's
    /// spelling of them).
    ///
    /// Both words are tokenless ordinary identifiers everywhere; the parser
    /// recognizes them only in infix equality position (and retired prefix
    /// negation) to emit fail-closed diagnostics pointing to `⊨`, `⊭`, or `¬`.
    RetiredTypeTest,

    /// Retired declaration word (`generis`, and every reader pack's spelling of
    /// it).
    ///
    /// The word stays live in its modifier slots, but its declaration shape is
    /// answered with `StaticDeclRetired` / `StaticMemberRetired`. A spelling
    /// suggestion must never propose it as the keyword a misspelling meant.
    RetiredDeclaration,

    /// Statement-initial transfer keyword (`tacet`).
    StatementIntroducer,

    /// Marker inside a declaration or dispatch
    /// (`sub` / `implet` / `omnia` / `sponte`).
    DeclarationMarker,

    /// Modifier word directly after `fac` (`omnia` / `gregatim` / `machina` / `idonea`).
    DoModifier,

    /// Route expression in expression or statement position (`ad`).
    RouteExpression,

    /// Convert-hint clause after a `↦` target type (`u32 via hex`).
    ConversionHint,

    /// Conversion policy word after `via` (`le` / `be` / `hex` / `bin` / `oct` /
    /// `code` / `floor` / `ceil` / `trunc` / `half_even`).
    ConversionPolicy,

    /// Policy word in a tensor method generic argument.
    TensorMethodPolicy,

    /// Head of a field map expression (`mapa ex source …`).
    MapHead,

    /// Head of a reduce expression (`reducta via Op ex source …`; `reducta`, and
    /// `via` as the mandatory operator introducer).
    ReductionHead,

    /// Operator word after `reducta via` (`summa` / `factum` / `maxima` /
    /// `minima` / `argmaxima` / `argminima` / `omnia` / `quilibet` /
    /// `numeratio` / `prima`).
    ReductionOperator,

    /// Grouping word after the source and optional `apud` clause (`pro`).
    ReductionGroup,

    /// Element-wise modifier right after `vel` (`vel singula v`): fill each none cell.
    CoalesceEach,

    /// Grouping word in an ordered prefix scan (`pro`).
    ScanGroup,

    /// Head of the `ordinata via Dir ex source …` sort expression
    /// (`ordinata`, with `via` as the mandatory direction introducer).
    SortHead,

    /// Direction word after `ordinata via` (`ascendens` / `descendens`).
    SortDirection,

    /// Key-list introducer in `ordinata ex|de source secundum [...]` (`secundum`, en `by`).
    SortKeyClause,

    /// Pairing / lockstep separator (`cum`) in `itera`, `reducta`, `discerne`,
    /// and positive constraint clause in `spatium` / space refinements.
    PairingSeparator,

    /// Space negative constraint clause introducer (`sine`, en `without`).
    SpaceConstraint,

    /// `fer` clause introducer in a carried reduction expression.
    CarriedReductionCarry,

    /// Statement-initial `siste` inside a carried reduction body.
    CarriedReductionStop,

    /// Head of the ordered `scan` expression.
    ScanHead,

    /// Inclusive/exclusive mode introducer in a scan expression.
    ScanTotal,

    /// Inclusive or exclusive scan mode after `total`.
    ScanTotalMode,

    /// Ordering clause introducer in a scan expression.
    ScanOrder,
}

/// Descriptive category for diagnostics and reference tooling.
///
/// Categories do not determine lexical acceptance or permitted parser slots;
/// use [`KeywordScope`] for ownership. A category can include tokenless rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeywordKind {
    /// Declaration-introducing syntax.
    Declaration,

    /// Declaration or behavior modifier.
    Modifier,

    /// Branching, looping, or pattern-control syntax.
    ControlFlow,

    /// Function or loop transfer syntax.
    Transfer,

    /// Error and assertion syntax.
    ErrorHandling,

    /// Async, generator, or closure-adjacent syntax.
    Async,

    /// Built-in literal spelling.
    Literal,

    /// Word operator.
    Operator,

    /// Object, self, contract, or construction syntax.
    Object,

    /// Type conversion or construction syntax.
    TypeOperation,

    /// User-visible output helper.
    Output,

    /// Program entrypoint surface.
    EntryPoint,

    /// Endpoint binding syntax.
    Endpoint,

    /// Miscellaneous language surface not yet split into a narrower category.
    Misc,

    /// Range operator word.
    Range,

    /// Test declaration or test modifier syntax.
    Testing,

    /// Annotation metadata.
    Annotation,
}

/// Typed canonical Latin keyword identity covering every row in [`KEYWORD_SPECS`].
///
/// Unlike [`TokenKind`], this enum covers both token-bearing and tokenless contextual
/// keywords in 1-to-1 correspondence with the registry, so parser slots and the Faber
/// source emitter never compare or pass raw Latin keyword strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeywordId {
    /// Canonical registry key `discretio`.
    Discretio,
    /// Canonical registry key `fixum`.
    Fixum,
    /// Canonical registry key `functio`.
    Functio,
    /// Canonical registry key `genus`.
    Genus,
    /// Canonical registry key `iuncta`.
    Iuncta,
    /// Canonical registry key `implendum`.
    Implendum,
    /// Canonical registry key `importa`.
    Importa,
    /// Canonical registry key `regio`.
    Regio,
    /// Canonical registry key `modulus`.
    Modulus,
    /// Canonical registry key `ordo`.
    Ordo,
    /// Canonical registry key `sit`.
    Sit,
    /// Canonical registry key `typus`.
    Typus,
    /// Canonical registry key `columna`.
    Columna,
    /// Canonical registry key `schema`.
    Schema,
    /// Canonical registry key `varia`.
    Varia,
    /// Canonical registry key `ceteri`.
    Ceteri,
    /// Canonical registry key `errata`.
    Errata,
    /// Canonical registry key `exitus`.
    Exitus,
    /// Canonical registry key `generis`.
    Generis,
    /// Canonical registry key `iacit`.
    Iacit,
    /// Canonical registry key `immutata`.
    Immutata,
    /// Canonical registry key `interna`.
    Interna,
    /// Canonical registry key `captura`.
    Captura,
    /// Canonical registry key `purus`.
    Purus,
    /// Canonical registry key `arena`.
    Arena,
    /// Canonical registry key `magnitudo`.
    Magnitudo,
    /// Canonical registry key `signatus`.
    Signatus,
    /// Canonical registry key `insignatus`.
    Insignatus,
    /// Canonical registry key `bits`.
    Bits,
    /// Canonical registry key `verbum`.
    Verbum,
    /// Canonical registry key `pagina`.
    Pagina,
    /// Canonical registry key `optiones`.
    Optiones,
    /// Canonical registry key `privata`.
    Privata,
    /// Canonical registry key `protecta`.
    Protecta,
    /// Canonical registry key `publica`.
    Publica,
    /// Canonical registry key `visibilitas`.
    Visibilitas,
    /// Canonical registry key `sponte`.
    Sponte,
    /// Canonical registry key `apud`.
    Apud,
    /// Canonical registry key `casu`.
    Casu,
    /// Canonical registry key `ceterum`.
    Ceterum,
    /// Canonical registry key `custodi`.
    Custodi,
    /// Canonical registry key `discerne`.
    Discerne,
    /// Canonical registry key `donec`.
    Donec,
    /// Canonical registry key `dum`.
    Dum,
    /// Canonical registry key `elige`.
    Elige,
    /// Canonical registry key `ergo`.
    Ergo,
    /// Canonical registry key `fac`.
    Fac,
    /// Canonical registry key `itera`.
    Itera,
    /// Canonical registry key `secus`.
    Secus,
    /// Canonical registry key `si`.
    Si,
    /// Canonical registry key `sin`.
    Sin,
    /// Canonical registry key `ubi` for the prefix value conditional.
    Ubi,
    /// Canonical registry key `perge`.
    Perge,
    /// Canonical registry key `redde`.
    Redde,
    /// Canonical registry key `rumpe`.
    Rumpe,
    /// Canonical registry key `tacet`.
    Tacet,
    /// Canonical registry key `adfirma`.
    Adfirma,
    /// Canonical registry key `cape`.
    Cape,
    /// Canonical registry key `capta`.
    Capta,
    /// Canonical registry key `iace`.
    Iace,
    /// Canonical registry key `mori`.
    Mori,
    /// Canonical registry key `requirit`.
    Requirit,
    /// Canonical registry key `reice`.
    Reice,
    /// Canonical registry key `cede`.
    Cede,
    /// Canonical registry key `clausura`.
    Clausura,
    /// Canonical registry key `fiet`.
    Fiet,
    /// Canonical registry key `fiunt`.
    Fiunt,
    /// Canonical registry key `flumen`.
    Flumen,
    /// Canonical registry key `exspecta`.
    Exspecta,
    /// Canonical registry key `falsum`.
    Falsum,
    /// Canonical registry key `nulla`.
    Nulla,
    /// Canonical registry key `verum`.
    Verum,
    /// Canonical registry key `nonnumerus`.
    Nonnumerus,
    /// Canonical registry key `vacua`.
    Vacua,
    /// Canonical registry key `summa`.
    Summa,
    /// Canonical registry key `filum`.
    Filum,
    /// Canonical registry key `maxima`.
    Maxima,
    /// Canonical registry key `minima`.
    Minima,
    /// Canonical registry key `mapa`.
    Mapa,
    /// Canonical registry key `reducta`.
    Reducta,
    /// Canonical registry key `cum`.
    Cum,
    /// Canonical registry key `fer`.
    Fer,
    /// Canonical registry key `siste`.
    Siste,
    /// Canonical registry key `pro`.
    Pro,
    /// Canonical registry key `factum`.
    Factum,
    /// Canonical registry key `numeratio`.
    Numeratio,
    /// Canonical registry key `quilibet`.
    Quilibet,
    /// Canonical registry key `argmaxima`.
    Argmaxima,
    /// Canonical registry key `argminima`.
    Argminima,
    /// Canonical registry key `prima`.
    Prima,
    /// Canonical registry key `le`.
    Le,
    /// Canonical registry key `be`.
    Be,
    /// Canonical registry key `hex`.
    Hex,
    /// Canonical registry key `bin`.
    Bin,
    /// Canonical registry key `oct`.
    Oct,
    /// Canonical registry key `code`.
    Code,
    /// Canonical registry key `floor`.
    Floor,
    /// Canonical registry key `ceil`.
    Ceil,
    /// Canonical registry key `trunc`.
    Trunc,
    /// Canonical registry key `half_even`.
    HalfEven,
    /// Canonical registry key `interleaved`.
    Interleaved,
    /// Canonical registry key `half`.
    Half,
    /// Canonical registry key `full`.
    Full,
    /// Canonical registry key `causal`.
    Causal,
    /// Canonical registry key `singula`.
    Singula,
    /// Canonical registry key `ordinata`.
    Ordinata,
    /// Canonical registry key `ascendens`.
    Ascendens,
    /// Canonical registry key `descendens`.
    Descendens,
    /// Canonical registry key `secundum` (en `by`).
    Secundum,
    /// Canonical registry key `inferior` (bisect lower bound).
    Inferior,
    /// Canonical registry key `superior` (bisect upper bound).
    Superior,
    /// Canonical registry key `scan`.
    Scan,
    /// Canonical registry key `scan_total`.
    ScanTotal,
    /// Canonical registry key `scan_inclusive`.
    ScanInclusive,
    /// Canonical registry key `scan_exclusive`.
    ScanExclusive,
    /// Canonical registry key `scan_order`.
    ScanOrder,
    /// Canonical registry key `aut`.
    Aut,
    /// Canonical registry key `est`.
    Est,
    /// Canonical registry key `et`.
    Et,
    /// Canonical registry key `non`.
    Non,
    /// Canonical registry key `vel`.
    Vel,
    /// Canonical registry key `ego`.
    Ego,
    /// Canonical registry key `finge`.
    Finge,
    /// Canonical registry key `implet`.
    Implet,
    /// Canonical registry key `mone`.
    Mone,
    /// Canonical registry key `nota`.
    Nota,
    /// Canonical registry key `scribe`.
    Scribe,
    /// Canonical registry key `vide`.
    Vide,
    /// Canonical registry key `argumenta`.
    Argumenta,
    /// Canonical registry key `incipit`.
    Incipit,
    /// Canonical registry key `responsum`.
    Responsum,
    /// Canonical registry key `externa`.
    Externa,
    /// Canonical registry key `aperi` (en `open`): channel-handle route opener.
    Aperi,
    /// Canonical registry key `ad`.
    Ad,
    /// Canonical registry key `ab`.
    Ab,
    /// Canonical registry key `retro` (en `reverse`): descending range head.
    Retro,
    /// Canonical registry key `de`.
    De,
    /// Canonical registry key `ex`.
    Ex,
    /// Canonical registry key `in`.
    In,
    /// Canonical registry key `own`.
    Own,
    /// Canonical registry key `copy`.
    Copy,
    /// Canonical registry key `axis`.
    Axis,
    /// Canonical registry key `lege`.
    Lege,
    /// Canonical registry key `lineam`.
    Lineam,
    /// Canonical registry key `omnia`.
    Omnia,
    /// Canonical registry key `gregatim`.
    Gregatim,
    /// Canonical registry key `idonea`.
    Idonea,
    /// Canonical registry key `machina`.
    Machina,
    /// Canonical registry key `praefixum`.
    Praefixum,
    /// Canonical registry key `insere`.
    Insere,
    /// Canonical registry key `scriptum`.
    Scriptum,
    /// Canonical registry key `sparge`.
    Sparge,
    /// Canonical registry key `ut`.
    Ut,
    /// Canonical registry key `via`.
    Via,
    /// Canonical registry key `ante`.
    Ante,
    /// Canonical registry key `inter`.
    Inter,
    /// Canonical registry key `intra`.
    Intra,
    /// Canonical registry key `per`.
    Per,
    /// Canonical registry key `usque`.
    Usque,
    /// Canonical registry key `erratur`.
    Erratur,
    /// Canonical registry key `fragilis`.
    Fragilis,
    /// Canonical registry key `futurum`.
    Futurum,
    /// Canonical registry key `metior`.
    Metior,
    /// Canonical registry key `omitte`.
    Omitte,
    /// Canonical registry key `postpara`.
    Postpara,
    /// Canonical registry key `postparabit`.
    Postparabit,
    /// Canonical registry key `praepara`.
    Praepara,
    /// Canonical registry key `praeparabit`.
    Praeparabit,
    /// Canonical registry key `proba`.
    Proba,
    /// Canonical registry key `probandum`.
    Probandum,
    /// Canonical registry key `repete`.
    Repete,
    /// Canonical registry key `solum`.
    Solum,
    /// Canonical registry key `solum_in`.
    SolumIn,
    /// Canonical registry key `tag`.
    Tag,
    /// Canonical registry key `temporis`.
    Temporis,
    /// Canonical registry key `brevis`.
    Brevis,
    /// Canonical registry key `binding`.
    Binding,
    /// Canonical registry key `param`.
    Param,
    /// Canonical registry key `allowed`.
    Allowed,
    /// Canonical registry key `methodus`.
    Methodus,
    /// Canonical registry key `forma`.
    Template,
    /// Canonical registry key `route`.
    Route,
    /// Canonical registry key `role`.
    Role,
    /// Canonical registry key `tier`.
    Tier,
    /// Canonical registry key `since`.
    Since,
    /// Canonical registry key `note`.
    Note,
    /// Canonical registry key `replace`.
    Replace,
    /// Canonical registry key `retired`.
    Retired,
    /// Canonical registry key `ratio`.
    Ratio,
    /// Canonical registry key `target`.
    Target,
    /// Canonical registry key `field`.
    Field,
    /// Canonical registry key `json`.
    Json,
    /// Canonical registry key `alias`.
    Alias,
    /// Canonical registry key `contract`.
    Contract,
    /// Canonical registry key `shader_contract`.
    ShaderContract,
    /// Canonical registry key `meta`.
    Meta,
    /// Canonical lane value `air`.
    Air,
    /// Canonical lane value `mir`.
    Mir,
    /// Canonical lane value `hir-direct`.
    HirDirect,
    /// Canonical registry key `backward`.
    Backward,
    /// Canonical registry key `ordering`.
    Ordering,
    /// Canonical registry key `closing`.
    Closing,
    /// Canonical registry key `sinking`.
    Sinking,
    /// Canonical registry key `vertex_layout`.
    VertexLayout,
    /// Canonical registry key `varying`.
    Varying,
    /// Canonical registry key `fragment_output`.
    FragmentOutput,
    /// Canonical registry key `pipeline`.
    Pipeline,
    /// Canonical registry key `resource_binding`.
    ResourceBinding,
    /// Canonical registry key `bound_resource_binding`.
    BoundResourceBinding,
    /// Canonical registry key `annotatio`.
    Annotatio,
    /// Canonical registry key `versio`.
    Versio,
    /// Canonical registry key `imperia`.
    Imperia,
    /// Canonical registry key `cli`.
    Cli,
    /// Canonical registry key `commune`.
    Commune,
    /// Canonical registry key `cursor`.
    Cursor,
    /// Canonical registry key `descriptio`.
    Descriptio,
    /// Canonical registry key `futura`.
    Futura,
    /// Canonical registry key `imperium`.
    Imperium,
    /// Canonical registry key `longum`.
    Longum,
    /// Canonical registry key `laxus`.
    Laxus,
    /// Canonical registry key `intutus`.
    Intutus,
    /// Canonical registry key `lane`.
    Lane,
    /// Canonical registry key `operandus`.
    Operandus,
    /// Canonical registry key `optio`.
    Optio,
    /// Canonical registry key `ubique`.
    Ubique,
    /// Canonical registry key `conversion`.
    Conversion,
    /// Canonical registry key `conversio`.
    Conversio,
    /// Canonical registry key `nucleum`.
    Nucleum,
    /// Canonical registry key `fragment`.
    Fragment,
    /// Canonical registry key `nondum`.
    Nondum,
    /// Canonical registry key `verte`.
    Verte,
    /// Canonical registry key `nomen`.
    Nomen,
    /// Canonical registry key `radix`.
    Radix,
    /// Canonical registry key `faber`.
    Faber,
    /// Canonical registry key `obsoletum`.
    Obsoletum,
    /// Canonical registry key `permitte`.
    Permitte,
    /// Canonical registry key `nega`.
    Nega,
    /// Canonical registry key `spatium` (en `space`; contextual).
    Spatium,
    /// Canonical registry key `punctum` (en `point`; contextual).
    Punctum,
    /// Domain-indexed field type (en `field`).
    Ager,
    /// Canonical registry key `sine` (en `without`; contextual).
    Sine,
}

impl KeywordId {
    /// Every canonical keyword identity in [`KEYWORD_SPECS`] declaration order.
    pub const ALL: [Self; 241] = [
        Self::Discretio,
        Self::Fixum,
        Self::Functio,
        Self::Genus,
        Self::Iuncta,
        Self::Implendum,
        Self::Importa,
        Self::Regio,
        Self::Modulus,
        Self::Ordo,
        Self::Sit,
        Self::Typus,
        Self::Columna,
        Self::Schema,
        Self::Varia,
        Self::Ceteri,
        Self::Errata,
        Self::Exitus,
        Self::Generis,
        Self::Iacit,
        Self::Immutata,
        Self::Interna,
        Self::Captura,
        Self::Purus,
        Self::Arena,
        Self::Magnitudo,
        Self::Signatus,
        Self::Insignatus,
        Self::Bits,
        Self::Verbum,
        Self::Pagina,
        Self::Optiones,
        Self::Privata,
        Self::Protecta,
        Self::Publica,
        Self::Visibilitas,
        Self::Sponte,
        Self::Apud,
        Self::Casu,
        Self::Ceterum,
        Self::Custodi,
        Self::Discerne,
        Self::Donec,
        Self::Dum,
        Self::Elige,
        Self::Ergo,
        Self::Fac,
        Self::Itera,
        Self::Secus,
        Self::Si,
        Self::Sin,
        Self::Ubi,
        Self::Perge,
        Self::Redde,
        Self::Rumpe,
        Self::Tacet,
        Self::Adfirma,
        Self::Cape,
        Self::Capta,
        Self::Iace,
        Self::Mori,
        Self::Requirit,
        Self::Reice,
        Self::Cede,
        Self::Clausura,
        Self::Fiet,
        Self::Fiunt,
        Self::Flumen,
        Self::Exspecta,
        Self::Falsum,
        Self::Nulla,
        Self::Verum,
        Self::Nonnumerus,
        Self::Vacua,
        Self::Summa,
        Self::Filum,
        Self::Maxima,
        Self::Minima,
        Self::Mapa,
        Self::Reducta,
        Self::Cum,
        Self::Fer,
        Self::Siste,
        Self::Pro,
        Self::Factum,
        Self::Numeratio,
        Self::Quilibet,
        Self::Argmaxima,
        Self::Argminima,
        Self::Prima,
        Self::Le,
        Self::Be,
        Self::Hex,
        Self::Bin,
        Self::Oct,
        Self::Code,
        Self::Floor,
        Self::Ceil,
        Self::Trunc,
        Self::HalfEven,
        Self::Interleaved,
        Self::Half,
        Self::Full,
        Self::Causal,
        Self::Singula,
        Self::Ordinata,
        Self::Ascendens,
        Self::Descendens,
        Self::Secundum,
        Self::Inferior,
        Self::Superior,
        Self::Scan,
        Self::ScanTotal,
        Self::ScanInclusive,
        Self::ScanExclusive,
        Self::ScanOrder,
        Self::Aut,
        Self::Est,
        Self::Et,
        Self::Non,
        Self::Vel,
        Self::Ego,
        Self::Finge,
        Self::Implet,
        Self::Mone,
        Self::Nota,
        Self::Scribe,
        Self::Vide,
        Self::Argumenta,
        Self::Incipit,
        Self::Responsum,
        Self::Externa,
        Self::Aperi,
        Self::Ad,
        Self::Ab,
        Self::Retro,
        Self::De,
        Self::Ex,
        Self::In,
        Self::Own,
        Self::Copy,
        Self::Axis,
        Self::Lege,
        Self::Lineam,
        Self::Omnia,
        Self::Gregatim,
        Self::Idonea,
        Self::Machina,
        Self::Praefixum,
        Self::Insere,
        Self::Scriptum,
        Self::Sparge,
        Self::Ut,
        Self::Via,
        Self::Ante,
        Self::Inter,
        Self::Intra,
        Self::Per,
        Self::Usque,
        Self::Erratur,
        Self::Fragilis,
        Self::Futurum,
        Self::Metior,
        Self::Omitte,
        Self::Postpara,
        Self::Postparabit,
        Self::Praepara,
        Self::Praeparabit,
        Self::Proba,
        Self::Probandum,
        Self::Repete,
        Self::Solum,
        Self::SolumIn,
        Self::Tag,
        Self::Temporis,
        Self::Brevis,
        Self::Binding,
        Self::Param,
        Self::Allowed,
        Self::Methodus,
        Self::Template,
        Self::Route,
        Self::Role,
        Self::Tier,
        Self::Since,
        Self::Note,
        Self::Replace,
        Self::Retired,
        Self::Ratio,
        Self::Target,
        Self::Field,
        Self::Json,
        Self::Alias,
        Self::Contract,
        Self::ShaderContract,
        Self::Meta,
        Self::Air,
        Self::Mir,
        Self::HirDirect,
        Self::Backward,
        Self::Ordering,
        Self::Closing,
        Self::Sinking,
        Self::VertexLayout,
        Self::Varying,
        Self::FragmentOutput,
        Self::Pipeline,
        Self::ResourceBinding,
        Self::BoundResourceBinding,
        Self::Annotatio,
        Self::Versio,
        Self::Imperia,
        Self::Cli,
        Self::Commune,
        Self::Cursor,
        Self::Descriptio,
        Self::Futura,
        Self::Imperium,
        Self::Longum,
        Self::Laxus,
        Self::Intutus,
        Self::Lane,
        Self::Operandus,
        Self::Optio,
        Self::Ubique,
        Self::Conversion,
        Self::Conversio,
        Self::Nucleum,
        Self::Fragment,
        Self::Nondum,
        Self::Verte,
        Self::Nomen,
        Self::Radix,
        Self::Faber,
        Self::Obsoletum,
        Self::Permitte,
        Self::Nega,
        Self::Spatium,
        Self::Punctum,
        Self::Ager,
        Self::Sine,
    ];

    /// Return the exact canonical Latin registry key for this keyword identity.
    #[must_use]
    pub const fn canonical_key(self) -> &'static str {
        match self {
            Self::Mapa => "mapa",
            Self::Discretio => "discretio",
            Self::Fixum => "fixum",
            Self::Functio => "functio",
            Self::Genus => "genus",
            Self::Iuncta => "iuncta",
            Self::Implendum => "implendum",
            Self::Importa => "importa",
            Self::Regio => "regio",
            Self::Modulus => "modulus",
            Self::Ordo => "ordo",
            Self::Sit => "sit",
            Self::Typus => "typus",
            Self::Columna => "columna",
            Self::Schema => "schema",
            Self::Varia => "varia",
            Self::Ceteri => "ceteri",
            Self::Errata => "errata",
            Self::Exitus => "exitus",
            Self::Generis => "generis",
            Self::Iacit => "iacit",
            Self::Immutata => "immutata",
            Self::Interna => "interna",
            Self::Captura => "captura",
            Self::Json => "json",
            Self::Alias => "alias",
            Self::Contract => "contract",
            Self::ShaderContract => "shader_contract",
            Self::Meta => "meta",
            Self::Air => "air",
            Self::Mir => "mir",
            Self::HirDirect => "hir-direct",
            Self::Backward => "backward",
            Self::Ordering => "ordering",
            Self::Closing => "closing",
            Self::Sinking => "sinking",
            Self::VertexLayout => "vertex_layout",
            Self::Varying => "varying",
            Self::FragmentOutput => "fragment_output",
            Self::Pipeline => "pipeline",
            Self::ResourceBinding => "resource_binding",
            Self::BoundResourceBinding => "bound_resource_binding",
            Self::Purus => "purus",
            Self::Arena => "arena",
            Self::Magnitudo => "magnitudo",
            Self::Signatus => "signatus",
            Self::Insignatus => "insignatus",
            Self::Bits => "bits",
            Self::Verbum => "verbum",
            Self::Pagina => "pagina",
            Self::Optiones => "optiones",
            Self::Privata => "privata",
            Self::Protecta => "protecta",
            Self::Publica => "publica",
            Self::Visibilitas => "visibilitas",
            Self::Sponte => "sponte",
            Self::Apud => "apud",
            Self::Casu => "casu",
            Self::Ceterum => "ceterum",
            Self::Custodi => "custodi",
            Self::Discerne => "discerne",
            Self::Donec => "donec",
            Self::Dum => "dum",
            Self::Elige => "elige",
            Self::Ergo => "ergo",
            Self::Fac => "fac",
            Self::Itera => "itera",
            Self::Secus => "secus",
            Self::Si => "si",
            Self::Sin => "sin",
            Self::Ubi => "ubi",
            Self::Perge => "perge",
            Self::Redde => "redde",
            Self::Rumpe => "rumpe",
            Self::Tacet => "tacet",
            Self::Adfirma => "adfirma",
            Self::Cape => "cape",
            Self::Capta => "capta",
            Self::Iace => "iace",
            Self::Mori => "mori",
            Self::Requirit => "requirit",
            Self::Reice => "reice",
            Self::Cede => "cede",
            Self::Clausura => "clausura",
            Self::Fiet => "fiet",
            Self::Fiunt => "fiunt",
            Self::Flumen => "flumen",
            Self::Exspecta => "exspecta",
            Self::Falsum => "falsum",
            Self::Nulla => "nulla",
            Self::Verum => "verum",
            Self::Nonnumerus => "nonnumerus",
            Self::Vacua => "vacua",
            Self::Summa => "summa",
            Self::Filum => "filum",
            Self::Maxima => "maxima",
            Self::Minima => "minima",
            Self::Reducta => "reducta",
            Self::Cum => "cum",
            Self::Fer => "fer",
            Self::Siste => "siste",
            Self::Pro => "pro",
            Self::Factum => "factum",
            Self::Numeratio => "numeratio",
            Self::Quilibet => "quilibet",
            Self::Argmaxima => "argmaxima",
            Self::Argminima => "argminima",
            Self::Prima => "prima",
            Self::Le => "le",
            Self::Be => "be",
            Self::Hex => "hex",
            Self::Bin => "bin",
            Self::Oct => "oct",
            Self::Code => "code",
            Self::Floor => "floor",
            Self::Ceil => "ceil",
            Self::Trunc => "trunc",
            Self::HalfEven => "half_even",
            Self::Interleaved => "interleaved",
            Self::Half => "half",
            Self::Full => "full",
            Self::Causal => "causal",
            Self::Singula => "singula",
            Self::Ordinata => "ordinata",
            Self::Ascendens => "ascendens",
            Self::Descendens => "descendens",
            Self::Secundum => "secundum",
            Self::Inferior => "inferior",
            Self::Superior => "superior",
            Self::Scan => "scan",
            Self::ScanTotal => "scan_total",
            Self::ScanInclusive => "scan_inclusive",
            Self::ScanExclusive => "scan_exclusive",
            Self::ScanOrder => "scan_order",
            Self::Aut => "aut",
            Self::Est => "est",
            Self::Et => "et",
            Self::Non => "non",
            Self::Vel => "vel",
            Self::Ego => "ego",
            Self::Finge => "finge",
            Self::Implet => "implet",
            Self::Mone => "mone",
            Self::Nota => "nota",
            Self::Scribe => "scribe",
            Self::Vide => "vide",
            Self::Argumenta => "argumenta",
            Self::Incipit => "incipit",
            Self::Responsum => "responsum",
            Self::Externa => "externa",
            Self::Aperi => "aperi",
            Self::Ad => "ad",
            Self::Ab => "ab",
            Self::Retro => "retro",
            Self::De => "de",
            Self::Ex => "ex",
            Self::In => "in",
            Self::Own => "own",
            Self::Copy => "copy",
            Self::Axis => "axis",
            Self::Lege => "lege",
            Self::Lineam => "lineam",
            Self::Omnia => "omnia",
            Self::Gregatim => "gregatim",
            Self::Idonea => "idonea",
            Self::Machina => "machina",
            Self::Praefixum => "praefixum",
            Self::Insere => "insere",
            Self::Scriptum => "scriptum",
            Self::Sparge => "sparge",
            Self::Ut => "ut",
            Self::Via => "via",
            Self::Ante => "ante",
            Self::Inter => "inter",
            Self::Intra => "intra",
            Self::Per => "per",
            Self::Usque => "usque",
            Self::Erratur => "erratur",
            Self::Fragilis => "fragilis",
            Self::Futurum => "futurum",
            Self::Metior => "metior",
            Self::Omitte => "omitte",
            Self::Postpara => "postpara",
            Self::Postparabit => "postparabit",
            Self::Praepara => "praepara",
            Self::Praeparabit => "praeparabit",
            Self::Proba => "proba",
            Self::Probandum => "probandum",
            Self::Repete => "repete",
            Self::Solum => "solum",
            Self::SolumIn => "solum_in",
            Self::Tag => "tag",
            Self::Temporis => "temporis",
            Self::Brevis => "brevis",
            Self::Binding => "binding",
            Self::Param => "param",
            Self::Allowed => "allowed",
            Self::Methodus => "methodus",
            Self::Template => "forma",
            Self::Route => "route",
            Self::Role => "role",
            Self::Tier => "tier",
            Self::Since => "since",
            Self::Note => "note",
            Self::Replace => "replace",
            Self::Retired => "retired",
            Self::Ratio => "ratio",
            Self::Target => "target",
            Self::Field => "field",
            Self::Annotatio => "annotatio",
            Self::Versio => "versio",
            Self::Imperia => "imperia",
            Self::Cli => "cli",
            Self::Commune => "commune",
            Self::Cursor => "cursor",
            Self::Descriptio => "descriptio",
            Self::Futura => "futura",
            Self::Imperium => "imperium",
            Self::Longum => "longum",
            Self::Laxus => "laxus",
            Self::Intutus => "intutus",
            Self::Lane => "lane",
            Self::Operandus => "operandus",
            Self::Optio => "optio",
            Self::Ubique => "ubique",
            Self::Conversion => "conversion",
            Self::Conversio => "conversio",
            Self::Nucleum => "nucleum",
            Self::Fragment => "fragment",
            Self::Nondum => "nondum",
            Self::Verte => "verte",
            Self::Nomen => "nomen",
            Self::Radix => "radix",
            Self::Faber => "faber",
            Self::Obsoletum => "obsoletum",
            Self::Permitte => "permitte",
            Self::Nega => "nega",
            Self::Spatium => "spatium",
            Self::Punctum => "punctum",
            Self::Ager => "ager",
            Self::Sine => "sine",
        }
    }

    /// Resolve an exact canonical Latin registry key to its typed keyword identity.
    #[must_use]
    pub fn from_canonical_key(text: &str) -> Option<Self> {
        lookup_keyword_spec(text).map(|spec| spec.id)
    }

    /// Return the unit [`TokenKind`] for this keyword when the row is token-bearing.
    #[must_use]
    pub fn token_kind(self) -> Option<TokenKind> {
        lookup_keyword_spec_by_id(self).token_kind.clone()
    }

    /// Resolve a keyword-bearing [`TokenKind`] to its preferred [`KeywordId`].
    #[must_use]
    pub fn from_token_kind(kind: &TokenKind) -> Option<Self> {
        lookup_keyword_spec_for_token(kind).map(|spec| spec.id)
    }
}

/// One canonical-registry spelling and its keyword identity and ownership.
///
/// Rows describe the Latin registry, not a localized reader's accepted words.
/// Both token-bearing and tokenless rows can be claimed contextually by the
/// parser. Neither `token_kind` nor `scope` makes a word globally reserved.
#[derive(Debug, Clone)]
pub struct KeywordSpec {
    /// Typed canonical Latin identity matching [`Self::text`] in 1-to-1 correspondence.
    pub id: KeywordId,

    /// Exact Latin spelling used as a registry key; no reader-locale translation is stored.
    pub text: &'static str,

    /// Locale-independent unit token identity, never emitted as a keyword by the scanner.
    ///
    /// `None` means the parser must claim the word by Latin key rather than a
    /// token variant, not that the spelling is unused or unrecognized.
    pub token_kind: Option<TokenKind>,

    /// Contextual ownership, annotation/test status, or alias metadata for this spelling.
    pub scope: KeywordScope,

    /// Taxonomy bucket used by diagnostics and reference tooling.
    pub category: KeywordKind,
}

impl KeywordSpec {
    /// Return whether this keyword has an identity token.
    ///
    /// The lexer never emits keyword tokens, so this is identity presence, not
    /// lexer emission. Tokenless rows such as `vacua` return false.
    #[must_use]
    pub fn currently_lexes_as_keyword(&self) -> bool {
        self.token_kind.is_some()
    }

    /// Return whether this keyword identity is a retired declaration word.
    ///
    /// Such a row keeps its live modifier slots, but the declaration shape is
    /// refused, so spelling suggestions must not propose it.
    #[must_use]
    pub fn is_retired_declaration(&self) -> bool {
        matches!(
            self.scope,
            KeywordScope::Contextual(owners)
                if owners.contains(&KeywordOwner::RetiredDeclaration)
        )
    }
}

/// Keyword family used for downstream reader-pack completeness checks.
///
/// Local validation establishes that the member list is nonempty and every
/// member has a registry row. It does not validate any translated pack.
#[derive(Debug, Clone)]
pub struct KeywordGroupSpec {
    /// Stable diagnostic group id, independent of locale spelling and declaration order.
    pub id: &'static str,

    /// Required Latin registry keys in declaration order.
    ///
    /// Keys rather than tokens keep tokenless members referenceable. Static
    /// groups must be nonempty; uniqueness is not checked by the group validator.
    pub members: &'static [&'static str],
}

/// Structural problem found in the static group registry, not in a reader pack.
///
/// Test-only shape of the registry self-check: `validate_keyword_groups`
/// returns these in group/member declaration order.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
enum KeywordGroupValidationError {
    /// The member slice is empty; `group` is the static diagnostic group id.
    MissingGroupMembers { group: &'static str },

    /// An unknown member key: `group` is its group id and `key` owns the missing Latin key.
    ///
    /// A tokenless row still counts as a known member and does not cause this error.
    UnknownMember { group: &'static str, key: String },
}

// Shared owner slices keep multi-slot spellings on one policy row rather than
// duplicating a text key. They are metadata; the parser still checks its grammar.
const GENUS_HEADER: &[KeywordOwner] = &[KeywordOwner::GenusHeader];
const GENUS_MEMBER_OR_FUNCTION_OR_DO_MODIFIER: &[KeywordOwner] = &[
    KeywordOwner::GenusMember,
    KeywordOwner::FunctionModifier,
    KeywordOwner::DoModifier,
    KeywordOwner::RetiredDeclaration,
];
const IMPORT_VISIBILITY_ANNOTATION_OR_MEMBER: &[KeywordOwner] = &[
    KeywordOwner::ImportVisibility,
    KeywordOwner::AnnotationName,
    KeywordOwner::MemberIdentifier,
];
const IMPORT_FIELD: &[KeywordOwner] = &[KeywordOwner::ImportField];
const ENTRY_FUNCTION_OR_PARAM_OR_MEMBER: &[KeywordOwner] = &[
    KeywordOwner::EntryModifier,
    KeywordOwner::FunctionModifier,
    KeywordOwner::DeclarationName,
    KeywordOwner::ParameterName,
    KeywordOwner::MemberIdentifier,
];
const NUCLEUM_HEAD: &[KeywordOwner] = &[
    KeywordOwner::AnnotationName,
    KeywordOwner::DeclarationIntroducer,
];
const ANNOTATION_MODIFIER_OR_KERNEL_MODE: &[KeywordOwner] =
    &[KeywordOwner::AnnotationModifier, KeywordOwner::KernelMode];
const ANNOTATION_NAME_OR_KERNEL_MODE: &[KeywordOwner] =
    &[KeywordOwner::AnnotationName, KeywordOwner::KernelMode];
const ANNOTATION_NAME: &[KeywordOwner] = &[KeywordOwner::AnnotationName];
const TYPE_PARAMETER: &[KeywordOwner] = &[KeywordOwner::TypeParameter];
const REST_PATTERN: &[KeywordOwner] =
    &[KeywordOwner::RestPattern, KeywordOwner::AnnotationModifier];
const FUNCTION_MODIFIER: &[KeywordOwner] = &[KeywordOwner::FunctionModifier];
const FUNCTION_OR_DO_MODIFIER: &[KeywordOwner] =
    &[KeywordOwner::FunctionModifier, KeywordOwner::DoModifier];
const ENTRY_OR_FUNCTION_MODIFIER: &[KeywordOwner] =
    &[KeywordOwner::EntryModifier, KeywordOwner::FunctionModifier];
const PARAMETER_MODE: &[KeywordOwner] = &[KeywordOwner::ParameterMode, KeywordOwner::IterationMode];
const ALIAS_MARKER: &[KeywordOwner] = &[KeywordOwner::AliasMarker];
const ITERATION_MODE: &[KeywordOwner] = &[KeywordOwner::IterationMode];
const SPREAD_EXPRESSION: &[KeywordOwner] = &[KeywordOwner::SpreadExpression];
const CALLABLE_POSTURE: &[KeywordOwner] = &[KeywordOwner::CallablePosture];
const CONTROL_OPERATION: &[KeywordOwner] = &[KeywordOwner::ControlOperation];
const TYPE_NAME: &[KeywordOwner] = &[KeywordOwner::TypeName];
const TYPE_NAME_OR_CONSTRUCTOR: &[KeywordOwner] =
    &[KeywordOwner::TypeName, KeywordOwner::Constructor];
const SCRIBE_STATEMENT: &[KeywordOwner] = &[KeywordOwner::ScribeStatement];
const BUILTIN_CALL: &[KeywordOwner] = &[KeywordOwner::BuiltinCall];
const LITERAL: &[KeywordOwner] = &[KeywordOwner::Literal];
const OPERATOR: &[KeywordOwner] = &[KeywordOwner::Operator];
const DECLARATION_INTRODUCER: &[KeywordOwner] = &[KeywordOwner::DeclarationIntroducer];
/// The writable-binding cell: `varia` (local, field, binder) and `in`
/// (parameter, argument marker) are one cell, so a pack spells them with one
/// word and the word is claimed in every position either key was.
const MUT_CELL: &[KeywordOwner] = &[
    KeywordOwner::DeclarationIntroducer,
    KeywordOwner::ParameterMode,
    KeywordOwner::IterationMode,
];
const CONTROL_FLOW: &[KeywordOwner] = &[KeywordOwner::ControlFlow];
const EXPRESSION_INTRODUCER: &[KeywordOwner] = &[KeywordOwner::ExpressionIntroducer];
const RANGE_OPERATOR: &[KeywordOwner] = &[KeywordOwner::RangeOperator];
const RETIRED_MEMBERSHIP: &[KeywordOwner] = &[KeywordOwner::RetiredMembership];
const RETIRED_TYPE_TEST: &[KeywordOwner] = &[KeywordOwner::RetiredTypeTest];
const STATEMENT_INTRODUCER: &[KeywordOwner] = &[KeywordOwner::StatementIntroducer];
const DECLARATION_MARKER: &[KeywordOwner] = &[KeywordOwner::DeclarationMarker];
const MAP_HEAD: &[KeywordOwner] = &[KeywordOwner::MapHead];
const REDUCTION_HEAD: &[KeywordOwner] = &[KeywordOwner::ReductionHead];
const REDUCTION_OPERATOR: &[KeywordOwner] = &[KeywordOwner::ReductionOperator];
const CONVERSION_POLICY: &[KeywordOwner] = &[KeywordOwner::ConversionPolicy];
const TENSOR_METHOD_POLICY: &[KeywordOwner] = &[KeywordOwner::TensorMethodPolicy];
const COALESCE_EACH: &[KeywordOwner] = &[KeywordOwner::CoalesceEach];
const REDUCTION_SCAN_GROUP: &[KeywordOwner] =
    &[KeywordOwner::ReductionGroup, KeywordOwner::ScanGroup];
const SORT_HEAD: &[KeywordOwner] = &[KeywordOwner::SortHead];
const SORT_DIRECTION: &[KeywordOwner] = &[KeywordOwner::SortDirection];
const SORT_KEY_CLAUSE: &[KeywordOwner] = &[KeywordOwner::SortKeyClause];
const PAIRING_SEPARATOR: &[KeywordOwner] = &[KeywordOwner::PairingSeparator];
const SPACE_CONSTRAINT: &[KeywordOwner] = &[KeywordOwner::SpaceConstraint];
const CARRIED_REDUCTION_CARRY: &[KeywordOwner] = &[KeywordOwner::CarriedReductionCarry];
const CARRIED_REDUCTION_STOP: &[KeywordOwner] = &[KeywordOwner::CarriedReductionStop];
const SCAN_HEAD: &[KeywordOwner] = &[KeywordOwner::ScanHead];
const SCAN_TOTAL: &[KeywordOwner] = &[KeywordOwner::ScanTotal];
const SCAN_TOTAL_MODE: &[KeywordOwner] = &[KeywordOwner::ScanTotalMode];
const SCAN_ORDER: &[KeywordOwner] = &[KeywordOwner::ScanOrder];
// `omnia` serves declaration markers, reduction operators, and `fac` modifiers;
// those slots share one spelling but still belong to separate grammar productions.
const DECLARATION_MARKER_OR_REDUCTION_OPERATOR: &[KeywordOwner] = &[
    KeywordOwner::DeclarationMarker,
    KeywordOwner::ReductionOperator,
    KeywordOwner::DoModifier,
];
// WHY: `machina` (en `device`) is claimed only directly after `fac`; everywhere
// else it stays an ordinary identifier, so `let int device ← 1` is legal.
const FAC_MODIFIER: &[KeywordOwner] = &[KeywordOwner::DoModifier];
const CONVERSION_HINT_REDUCTION_SCAN_HEAD: &[KeywordOwner] = &[
    KeywordOwner::ConversionHint,
    KeywordOwner::ReductionHead,
    KeywordOwner::ScanHead,
];
// WHY: `ad` opens the route expression; the `@ '<route>'` handler annotation
// moved to its own registry identity (`responsum`) so reader packs can spell
// the two ends apart (en: `call` opens, `answer` receives).
const ROUTE_EXPRESSION: &[KeywordOwner] = &[KeywordOwner::RouteExpression];
const ROUTE_HANDLER_HEAD: &[KeywordOwner] = &[
    KeywordOwner::AnnotationName,
    KeywordOwner::DeclarationIntroducer,
];
const ANNOTATION_MODIFIER: &[KeywordOwner] = &[KeywordOwner::AnnotationModifier];
// Test annotation spellings can be claimed after `@` as well as in the named
// contextual slots below. General name-slot exemptions are handled separately
// by `keyword_owner_is_identifier_like`; they are not encoded by these lists.
const TEST_ANNOTATION_NAME: &[KeywordOwner] = &[
    KeywordOwner::AnnotationName,
    KeywordOwner::DeclarationName,
    KeywordOwner::ParameterName,
    KeywordOwner::MemberIdentifier,
];

// Families are keyed by Latin spelling so completeness checks do not depend on
// token variants or on which reader locale supplies the source spelling.
const CONDITIONAL_GROUP: &[&str] = &["si", "sin", "secus"];
const CHOICE_GROUP: &[&str] = &["elige", "casu", "ceterum"];
const PATTERN_CHOICE_GROUP: &[&str] = &["discerne", "casu", "ceterum"];
const TRY_RECOVERY_GROUP: &[&str] = &["cape"];
const LOOP_GROUP: &[&str] = &["donec", "dum", "fac", "itera", "apud", "perge", "rumpe"];
const CLOSURE_GROUP: &[&str] = &["clausura", "nucleum"];
const RELATIONAL_VIEW_GROUP: &[&str] = &["schema", "columna"];

/// Static keyword families in declaration order, exposed through [`keyword_group_specs`].
///
/// Member keys refer into the Latin registry, including tokenless rows if listed.
/// The test-only group self-check validates structural references, not pack
/// translations.
pub static KEYWORD_GROUP_SPECS: &[KeywordGroupSpec] = &[
    KeywordGroupSpec {
        id: "conditional",
        members: CONDITIONAL_GROUP,
    },
    KeywordGroupSpec {
        id: "choice",
        members: CHOICE_GROUP,
    },
    KeywordGroupSpec {
        id: "pattern_choice",
        members: PATTERN_CHOICE_GROUP,
    },
    KeywordGroupSpec {
        id: "try_recovery",
        members: TRY_RECOVERY_GROUP,
    },
    KeywordGroupSpec {
        id: "loop",
        members: LOOP_GROUP,
    },
    KeywordGroupSpec {
        id: "closure",
        members: CLOSURE_GROUP,
    },
    KeywordGroupSpec {
        id: "relational_view",
        members: RELATIONAL_VIEW_GROUP,
    },
];

/// Latin spelling registry in deterministic declaration order.
///
/// Exposed through [`keyword_specs`]. Text keys must be unique, and token
/// identities must be unit variants for discriminant lookup. For shared
/// identities, place the canonical row last so reverse lookup selects it.
/// Index construction itself does not validate these rules.
pub static KEYWORD_SPECS: &[KeywordSpec] = &[
    // === Keywords: Declarations ===
    KeywordSpec {
        id: KeywordId::Discretio,
        text: "discretio",
        token_kind: Some(TokenKind::Discretio),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        id: KeywordId::Fixum,
        text: "fixum",
        token_kind: Some(TokenKind::Fixum),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        id: KeywordId::Functio,
        text: "functio",
        token_kind: Some(TokenKind::Functio),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        id: KeywordId::Genus,
        text: "genus",
        token_kind: Some(TokenKind::Genus),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        id: KeywordId::Iuncta,
        text: "iuncta",
        token_kind: Some(TokenKind::Iuncta),
        scope: KeywordScope::Contextual(TYPE_NAME_OR_CONSTRUCTOR),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        id: KeywordId::Implendum,
        text: "implendum",
        token_kind: Some(TokenKind::Implendum),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        id: KeywordId::Importa,
        text: "importa",
        token_kind: Some(TokenKind::Importa),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    // `regio` (en `module`) names the file. It is tokenless: the parser
    // claims it as a file-header declaration, while ordinary name uses retain
    // their identifier spelling.
    KeywordSpec {
        id: KeywordId::Regio,
        text: "regio",
        token_kind: None,
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        id: KeywordId::Modulus,
        text: "modulus",
        token_kind: Some(TokenKind::Modulus),
        scope: KeywordScope::Contextual(TYPE_NAME),
        category: KeywordKind::TypeOperation,
    },
    KeywordSpec {
        id: KeywordId::Ordo,
        text: "ordo",
        token_kind: Some(TokenKind::Ordo),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        id: KeywordId::Sit,
        text: "sit",
        token_kind: Some(TokenKind::Sit),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        id: KeywordId::Typus,
        text: "typus",
        token_kind: Some(TokenKind::Typus),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    // `schema` introduces a relational heading; `columna` declares one column
    // inside a schema body. Both claim the declaration-introducer slot.
    KeywordSpec {
        id: KeywordId::Columna,
        text: "columna",
        token_kind: Some(TokenKind::Columna),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        id: KeywordId::Schema,
        text: "schema",
        token_kind: Some(TokenKind::Schema),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        id: KeywordId::Varia,
        text: "varia",
        token_kind: Some(TokenKind::Varia),
        scope: KeywordScope::Contextual(MUT_CELL),
        category: KeywordKind::Declaration,
    },
    // === Keywords: Modifiers ===
    KeywordSpec {
        id: KeywordId::Ceteri,
        text: "ceteri",
        token_kind: Some(TokenKind::Ceteri),
        scope: KeywordScope::Contextual(REST_PATTERN),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        id: KeywordId::Errata,
        text: "errata",
        token_kind: Some(TokenKind::Errata),
        scope: KeywordScope::Contextual(FUNCTION_MODIFIER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        id: KeywordId::Exitus,
        text: "exitus",
        token_kind: Some(TokenKind::Exitus),
        scope: KeywordScope::Contextual(ENTRY_OR_FUNCTION_MODIFIER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        id: KeywordId::Generis,
        text: "generis",
        token_kind: Some(TokenKind::Generis),
        scope: KeywordScope::Contextual(GENUS_MEMBER_OR_FUNCTION_OR_DO_MODIFIER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        id: KeywordId::Iacit,
        text: "iacit",
        token_kind: Some(TokenKind::Iacit),
        scope: KeywordScope::Contextual(FUNCTION_MODIFIER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        id: KeywordId::Immutata,
        text: "immutata",
        token_kind: Some(TokenKind::Immutata),
        scope: KeywordScope::Contextual(FUNCTION_OR_DO_MODIFIER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        id: KeywordId::Interna,
        text: "interna",
        token_kind: Some(TokenKind::Interna),
        scope: KeywordScope::Contextual(IMPORT_VISIBILITY_ANNOTATION_OR_MEMBER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        id: KeywordId::Captura,
        text: "captura",
        token_kind: Some(TokenKind::Captura),
        scope: KeywordScope::Contextual(FUNCTION_MODIFIER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        id: KeywordId::Purus,
        text: "purus",
        token_kind: Some(TokenKind::Purus),
        scope: KeywordScope::Contextual(FUNCTION_OR_DO_MODIFIER),
        category: KeywordKind::Modifier,
    },
    // WHY: `arena` (en and la alike) is a contextual postfix function/method
    // modifier. Tokenless (`token_kind: None`) so user identifiers named
    // `arena` remain valid everywhere outside `func_modifier`.
    KeywordSpec {
        id: KeywordId::Arena,
        text: "arena",
        token_kind: None,
        scope: KeywordScope::Contextual(FUNCTION_MODIFIER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        id: KeywordId::Magnitudo,
        text: "magnitudo",
        token_kind: Some(TokenKind::Magnitudo),
        scope: KeywordScope::Contextual(TYPE_PARAMETER),
        category: KeywordKind::Modifier,
    },
    // `signatus` / `insignatus` (en `signed` / `unsigned`) are claimed only in
    // generic parameter lists before an identifier; elsewhere they are names.
    KeywordSpec {
        id: KeywordId::Signatus,
        text: "signatus",
        token_kind: Some(TokenKind::Signatus),
        scope: KeywordScope::Contextual(TYPE_PARAMETER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        id: KeywordId::Insignatus,
        text: "insignatus",
        token_kind: Some(TokenKind::Insignatus),
        scope: KeywordScope::Contextual(TYPE_PARAMETER),
        category: KeywordKind::Modifier,
    },
    // `bits` (en and la alike, matching the `b8`..`b64` markers) is claimed only in
    // generic parameter lists before an identifier; elsewhere it is a name.
    KeywordSpec {
        id: KeywordId::Bits,
        text: "bits",
        token_kind: Some(TokenKind::Bits),
        scope: KeywordScope::Contextual(TYPE_PARAMETER),
        category: KeywordKind::Modifier,
    },
    // `verbum` (en `word`) is claimed only in generic parameter lists before an
    // identifier; elsewhere it is a name.
    KeywordSpec {
        id: KeywordId::Verbum,
        text: "verbum",
        token_kind: Some(TokenKind::Verbum),
        scope: KeywordScope::Contextual(TYPE_PARAMETER),
        category: KeywordKind::Modifier,
    },
    // `pagina` (en `page`) is claimed only in generic parameter lists before an
    // identifier; elsewhere it is a name.
    KeywordSpec {
        id: KeywordId::Pagina,
        text: "pagina",
        token_kind: Some(TokenKind::Pagina),
        scope: KeywordScope::Contextual(TYPE_PARAMETER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        id: KeywordId::Optiones,
        text: "optiones",
        token_kind: Some(TokenKind::Optiones),
        scope: KeywordScope::Contextual(FUNCTION_MODIFIER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        id: KeywordId::Privata,
        text: "privata",
        token_kind: Some(TokenKind::Privata),
        scope: KeywordScope::Contextual(IMPORT_VISIBILITY_ANNOTATION_OR_MEMBER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        id: KeywordId::Protecta,
        text: "protecta",
        token_kind: Some(TokenKind::Protecta),
        scope: KeywordScope::Contextual(ANNOTATION_NAME),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        id: KeywordId::Publica,
        text: "publica",
        token_kind: Some(TokenKind::Publica),
        scope: KeywordScope::Contextual(IMPORT_VISIBILITY_ANNOTATION_OR_MEMBER),
        category: KeywordKind::Modifier,
    },
    // `visibilitas` names the visibility field of a braced import record
    // (`import { from = "…", visibility = public }`). It is claimed only in that
    // field-name slot and stays an ordinary identifier everywhere else.
    KeywordSpec {
        id: KeywordId::Visibilitas,
        text: "visibilitas",
        token_kind: None,
        scope: KeywordScope::Contextual(IMPORT_FIELD),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        id: KeywordId::Sponte,
        text: "sponte",
        token_kind: Some(TokenKind::Sponte),
        scope: KeywordScope::Contextual(DECLARATION_MARKER),
        category: KeywordKind::Modifier,
    },
    // === Keywords: Control flow ===
    KeywordSpec {
        id: KeywordId::Apud,
        text: "apud",
        token_kind: Some(TokenKind::Apud),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        id: KeywordId::Casu,
        text: "casu",
        token_kind: Some(TokenKind::Casu),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        id: KeywordId::Ceterum,
        text: "ceterum",
        token_kind: Some(TokenKind::Ceterum),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        id: KeywordId::Custodi,
        text: "custodi",
        token_kind: Some(TokenKind::Custodi),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        id: KeywordId::Discerne,
        text: "discerne",
        token_kind: Some(TokenKind::Discerne),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        id: KeywordId::Donec,
        text: "donec",
        token_kind: None,
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        id: KeywordId::Dum,
        text: "dum",
        token_kind: None,
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        id: KeywordId::Elige,
        text: "elige",
        token_kind: Some(TokenKind::Elige),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        id: KeywordId::Ergo,
        text: "ergo",
        token_kind: Some(TokenKind::Ergo),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        // Compact statement-body joint only; clausura uses glyph TokenKind::Therefore.
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        id: KeywordId::Fac,
        text: "fac",
        token_kind: Some(TokenKind::Fac),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        id: KeywordId::Itera,
        text: "itera",
        token_kind: Some(TokenKind::Itera),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        id: KeywordId::Secus,
        text: "secus",
        token_kind: Some(TokenKind::Secus),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        id: KeywordId::Si,
        text: "si",
        token_kind: Some(TokenKind::Si),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        id: KeywordId::Sin,
        text: "sin",
        token_kind: Some(TokenKind::Sin),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        id: KeywordId::Ubi,
        text: "ubi",
        token_kind: Some(TokenKind::Ubi),
        // Prefix value conditional `ubi c ergo a secus b`; contextual, so a
        // reader pack may still name a binding or call with the same word.
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    // === Keywords: Transfer ===
    KeywordSpec {
        id: KeywordId::Perge,
        text: "perge",
        token_kind: Some(TokenKind::Perge),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::Transfer,
    },
    KeywordSpec {
        id: KeywordId::Redde,
        text: "redde",
        token_kind: Some(TokenKind::Redde),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::Transfer,
    },
    KeywordSpec {
        id: KeywordId::Rumpe,
        text: "rumpe",
        token_kind: Some(TokenKind::Rumpe),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::Transfer,
    },
    KeywordSpec {
        id: KeywordId::Tacet,
        text: "tacet",
        token_kind: Some(TokenKind::Tacet),
        scope: KeywordScope::Contextual(STATEMENT_INTRODUCER),
        category: KeywordKind::Transfer,
    },
    // === Keywords: Error handling ===
    KeywordSpec {
        id: KeywordId::Adfirma,
        text: "adfirma",
        token_kind: Some(TokenKind::Adfirma),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ErrorHandling,
    },
    KeywordSpec {
        id: KeywordId::Cape,
        text: "cape",
        token_kind: Some(TokenKind::Cape),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ErrorHandling,
    },
    // `trap` is the capture boundary: an expression keyword that reifies the
    // error channel into a value union. Claimed only in expression-primary
    // position, so the spelling stays available as an ordinary identifier
    // everywhere else.
    KeywordSpec {
        id: KeywordId::Capta,
        text: "capta",
        token_kind: Some(TokenKind::Capta),
        scope: KeywordScope::Contextual(EXPRESSION_INTRODUCER),
        category: KeywordKind::ErrorHandling,
    },
    KeywordSpec {
        id: KeywordId::Iace,
        text: "iace",
        token_kind: Some(TokenKind::Iace),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ErrorHandling,
    },
    KeywordSpec {
        id: KeywordId::Mori,
        text: "mori",
        token_kind: Some(TokenKind::Mori),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ErrorHandling,
    },
    KeywordSpec {
        id: KeywordId::Requirit,
        text: "requirit",
        token_kind: Some(TokenKind::Requirit),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ErrorHandling,
    },
    KeywordSpec {
        id: KeywordId::Reice,
        text: "reice",
        token_kind: Some(TokenKind::Reice),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ErrorHandling,
    },
    // === Keywords: Async ===
    KeywordSpec {
        id: KeywordId::Cede,
        text: "cede",
        token_kind: Some(TokenKind::Cede),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::Async,
    },
    KeywordSpec {
        id: KeywordId::Clausura,
        text: "clausura",
        token_kind: Some(TokenKind::Clausura),
        scope: KeywordScope::Contextual(EXPRESSION_INTRODUCER),
        category: KeywordKind::Async,
    },
    // === Contextual callable-posture spellings ===
    // WHY: morphology-driven async/stream posture; claimed in signature slots,
    // not globally reserved.
    KeywordSpec {
        id: KeywordId::Fiet,
        text: "fiet",
        token_kind: Some(TokenKind::Fiet),
        scope: KeywordScope::Contextual(CALLABLE_POSTURE),
        category: KeywordKind::Async,
    },
    KeywordSpec {
        id: KeywordId::Fiunt,
        text: "fiunt",
        token_kind: Some(TokenKind::Fiunt),
        scope: KeywordScope::Contextual(CALLABLE_POSTURE),
        category: KeywordKind::Async,
    },
    KeywordSpec {
        id: KeywordId::Flumen,
        text: "flumen",
        token_kind: Some(TokenKind::Flumen),
        scope: KeywordScope::Contextual(CALLABLE_POSTURE),
        category: KeywordKind::Async,
    },
    // === Contextual control-operation spellings ===
    KeywordSpec {
        id: KeywordId::Exspecta,
        text: "exspecta",
        token_kind: Some(TokenKind::Exspecta),
        scope: KeywordScope::Contextual(CONTROL_OPERATION),
        category: KeywordKind::Async,
    },
    // === Keywords: Boolean/null ===
    KeywordSpec {
        id: KeywordId::Falsum,
        text: "falsum",
        token_kind: Some(TokenKind::Falsum),
        scope: KeywordScope::Contextual(LITERAL),
        category: KeywordKind::Literal,
    },
    // The null value `nulla` (en `null`) is distinct from the null type
    // `nihil` (en `none`), and carries its own token identity `Nulla`.
    KeywordSpec {
        id: KeywordId::Nulla,
        text: "nulla",
        token_kind: Some(TokenKind::Nulla),
        scope: KeywordScope::Contextual(LITERAL),
        category: KeywordKind::Literal,
    },
    KeywordSpec {
        id: KeywordId::Verum,
        text: "verum",
        token_kind: Some(TokenKind::Verum),
        scope: KeywordScope::Contextual(LITERAL),
        category: KeywordKind::Literal,
    },
    // `nonnumerus` is tokenless so the parser can claim it only in a literal
    // slot; calls and declaration/member names remain ordinary identifiers.
    KeywordSpec {
        id: KeywordId::Nonnumerus,
        text: "nonnumerus",
        token_kind: None,
        scope: KeywordScope::Contextual(LITERAL),
        category: KeywordKind::Literal,
    },
    // `vacua` is a tokenless empty-collection marker. Parser-owned expression
    // claiming and reader-pack spelling lookup use its Latin key directly;
    // absence of a token identity does not make the row inactive.
    KeywordSpec {
        id: KeywordId::Vacua,
        text: "vacua",
        token_kind: None,
        scope: KeywordScope::Contextual(EXPRESSION_INTRODUCER),
        category: KeywordKind::Literal,
    },
    // === Keywords: Reduction operators ===
    // `summa` is an operator only after `reducta via`; `filum` names the
    // optional sum carrier. Both remain tokenless and pack-driven.
    KeywordSpec {
        id: KeywordId::Summa,
        text: "summa",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_OPERATOR),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Filum,
        text: "filum",
        token_kind: None,
        scope: KeywordScope::Contextual(EXPRESSION_INTRODUCER),
        category: KeywordKind::Misc,
    },
    // `maxima`/`minima` are reduction operators only after `reducta via`.
    KeywordSpec {
        id: KeywordId::Maxima,
        text: "maxima",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_OPERATOR),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Minima,
        text: "minima",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_OPERATOR),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Mapa,
        text: "mapa",
        token_kind: None,
        scope: KeywordScope::Contextual(MAP_HEAD),
        category: KeywordKind::Misc,
    },
    // === Keywords: Reduce expression (`reducta via Op ex source`) ===
    // The `reducta` expression begins here; `pro` names the optional grouping key
    // after the source and `apud` clause, and the remaining rows are op words
    // claimed after `via`. All are tokenless: each lexes as an ordinary
    // identifier and is claimed by Latin key only in its grammar slot. The op
    // words `summa`, `maxima`, `minima`, and token-bearing `omnia` have separate rows.
    KeywordSpec {
        id: KeywordId::Reducta,
        text: "reducta",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_HEAD),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Cum,
        text: "cum",
        token_kind: None,
        scope: KeywordScope::Contextual(PAIRING_SEPARATOR),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Fer,
        text: "fer",
        token_kind: None,
        scope: KeywordScope::Contextual(CARRIED_REDUCTION_CARRY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Siste,
        text: "siste",
        token_kind: None,
        scope: KeywordScope::Contextual(CARRIED_REDUCTION_STOP),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Pro,
        text: "pro",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_SCAN_GROUP),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Factum,
        text: "factum",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_OPERATOR),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Numeratio,
        text: "numeratio",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_OPERATOR),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Quilibet,
        text: "quilibet",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_OPERATOR),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Argmaxima,
        text: "argmaxima",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_OPERATOR),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Argminima,
        text: "argminima",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_OPERATOR),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Prima,
        text: "prima",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_OPERATOR),
        category: KeywordKind::Misc,
    },
    // === Keywords: Conversion policy words (`x ↦ T via Policy`, `a ↤ x via Policy`) ===
    // Tokenless and pack-driven: each lexes as an ordinary identifier and is
    // claimed by canonical key only inside `parse_via_clause`.
    KeywordSpec {
        id: KeywordId::Le,
        text: "le",
        token_kind: None,
        scope: KeywordScope::Contextual(CONVERSION_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Be,
        text: "be",
        token_kind: None,
        scope: KeywordScope::Contextual(CONVERSION_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Hex,
        text: "hex",
        token_kind: None,
        scope: KeywordScope::Contextual(CONVERSION_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Bin,
        text: "bin",
        token_kind: None,
        scope: KeywordScope::Contextual(CONVERSION_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Oct,
        text: "oct",
        token_kind: None,
        scope: KeywordScope::Contextual(CONVERSION_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Code,
        text: "code",
        token_kind: None,
        scope: KeywordScope::Contextual(CONVERSION_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Floor,
        text: "floor",
        token_kind: None,
        scope: KeywordScope::Contextual(CONVERSION_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Ceil,
        text: "ceil",
        token_kind: None,
        scope: KeywordScope::Contextual(CONVERSION_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Trunc,
        text: "trunc",
        token_kind: None,
        scope: KeywordScope::Contextual(CONVERSION_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::HalfEven,
        text: "half_even",
        token_kind: None,
        scope: KeywordScope::Contextual(CONVERSION_POLICY),
        category: KeywordKind::Misc,
    },
    // Tokenless tensor method policy words remain ordinary identifiers.
    KeywordSpec {
        id: KeywordId::Interleaved,
        text: "interleaved",
        token_kind: None,
        scope: KeywordScope::Contextual(TENSOR_METHOD_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Half,
        text: "half",
        token_kind: None,
        scope: KeywordScope::Contextual(TENSOR_METHOD_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Full,
        text: "full",
        token_kind: None,
        scope: KeywordScope::Contextual(TENSOR_METHOD_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Causal,
        text: "causal",
        token_kind: None,
        scope: KeywordScope::Contextual(TENSOR_METHOD_POLICY),
        category: KeywordKind::Misc,
    },
    // `singula` right after `vel` makes the coalesce element-wise (ruling
    // 2026-11-16): each none cell becomes the fallback. Tokenless and claimed
    // only in that slot.
    KeywordSpec {
        id: KeywordId::Singula,
        text: "singula",
        token_kind: None,
        scope: KeywordScope::Contextual(COALESCE_EACH),
        category: KeywordKind::Misc,
    },
    // === Keywords: Sort expression (`ordinata via Dir ex source`) ===
    // `ordinata` heads the expression and `ascendens` / `descendens` name the
    // direction after `via`. All three are tokenless: each lexes as an
    // ordinary identifier and is claimed by Latin key only in its grammar slot.
    KeywordSpec {
        id: KeywordId::Ordinata,
        text: "ordinata",
        token_kind: None,
        scope: KeywordScope::Contextual(SORT_HEAD),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Ascendens,
        text: "ascendens",
        token_kind: None,
        scope: KeywordScope::Contextual(SORT_DIRECTION),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Descendens,
        text: "descendens",
        token_kind: None,
        scope: KeywordScope::Contextual(SORT_DIRECTION),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Secundum,
        text: "secundum",
        token_kind: None,
        scope: KeywordScope::Contextual(SORT_KEY_CLAUSE),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Inferior,
        text: "inferior",
        token_kind: None,
        scope: KeywordScope::Contextual(SORT_DIRECTION),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Superior,
        text: "superior",
        token_kind: None,
        scope: KeywordScope::Contextual(SORT_DIRECTION),
        category: KeywordKind::Misc,
    },
    // === Keywords: Ordered prefix scan ===
    // The scan mode words are shared as source spellings by all reader packs;
    // they remain contextual in the scan grammar slots.
    KeywordSpec {
        id: KeywordId::Scan,
        text: "scan",
        token_kind: None,
        scope: KeywordScope::Contextual(SCAN_HEAD),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::ScanTotal,
        text: "scan_total",
        token_kind: None,
        scope: KeywordScope::Contextual(SCAN_TOTAL),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::ScanInclusive,
        text: "scan_inclusive",
        token_kind: None,
        scope: KeywordScope::Contextual(SCAN_TOTAL_MODE),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::ScanExclusive,
        text: "scan_exclusive",
        token_kind: None,
        scope: KeywordScope::Contextual(SCAN_TOTAL_MODE),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::ScanOrder,
        text: "scan_order",
        token_kind: None,
        scope: KeywordScope::Contextual(SCAN_ORDER),
        category: KeywordKind::Misc,
    },
    // === Keywords: Logical operators ===
    KeywordSpec {
        id: KeywordId::Aut,
        text: "aut",
        token_kind: Some(TokenKind::Aut),
        scope: KeywordScope::Contextual(OPERATOR),
        category: KeywordKind::Operator,
    },
    // `est` is a retired type-test operator (`⊨` replaced it). Tokenless: the
    // parser claims it only in infix equality position to emit E1886;
    // everywhere else the spelling is an ordinary identifier.
    KeywordSpec {
        id: KeywordId::Est,
        text: "est",
        token_kind: None,
        scope: KeywordScope::Contextual(RETIRED_TYPE_TEST),
        category: KeywordKind::Operator,
    },
    KeywordSpec {
        id: KeywordId::Et,
        text: "et",
        token_kind: Some(TokenKind::Et),
        scope: KeywordScope::Contextual(OPERATOR),
        category: KeywordKind::Operator,
    },
    // `non` is a retired negation / type-test operator (`¬` and `⊭` replaced
    // it). Tokenless: everywhere outside retired-operator diagnostics the
    // spelling is an ordinary identifier.
    KeywordSpec {
        id: KeywordId::Non,
        text: "non",
        token_kind: None,
        scope: KeywordScope::Contextual(RETIRED_TYPE_TEST),
        category: KeywordKind::Operator,
    },
    KeywordSpec {
        id: KeywordId::Vel,
        text: "vel",
        token_kind: Some(TokenKind::Vel),
        scope: KeywordScope::Contextual(OPERATOR),
        category: KeywordKind::Operator,
    },
    // === Keywords: Objects ===
    KeywordSpec {
        id: KeywordId::Ego,
        text: "ego",
        token_kind: Some(TokenKind::Ego),
        scope: KeywordScope::Contextual(EXPRESSION_INTRODUCER),
        category: KeywordKind::Object,
    },
    KeywordSpec {
        id: KeywordId::Finge,
        text: "finge",
        token_kind: Some(TokenKind::Finge),
        scope: KeywordScope::Contextual(EXPRESSION_INTRODUCER),
        category: KeywordKind::Object,
    },
    KeywordSpec {
        id: KeywordId::Implet,
        text: "implet",
        token_kind: Some(TokenKind::Implet),
        scope: KeywordScope::Contextual(GENUS_HEADER),
        category: KeywordKind::Object,
    },
    // === Keywords: Output ===
    KeywordSpec {
        id: KeywordId::Mone,
        text: "mone",
        token_kind: Some(TokenKind::Mone),
        scope: KeywordScope::Contextual(SCRIBE_STATEMENT),
        category: KeywordKind::Output,
    },
    KeywordSpec {
        id: KeywordId::Nota,
        text: "nota",
        token_kind: Some(TokenKind::Nota),
        scope: KeywordScope::Contextual(SCRIBE_STATEMENT),
        category: KeywordKind::Output,
    },
    KeywordSpec {
        id: KeywordId::Scribe,
        text: "scribe",
        token_kind: Some(TokenKind::Scribe),
        scope: KeywordScope::Alias { canonical: "nota" },
        category: KeywordKind::Output,
    },
    KeywordSpec {
        id: KeywordId::Vide,
        text: "vide",
        token_kind: Some(TokenKind::Vide),
        scope: KeywordScope::Contextual(SCRIBE_STATEMENT),
        category: KeywordKind::Output,
    },
    // === Keywords: Entry points ===
    KeywordSpec {
        id: KeywordId::Argumenta,
        text: "argumenta",
        token_kind: Some(TokenKind::Argumenta),
        scope: KeywordScope::Contextual(ENTRY_FUNCTION_OR_PARAM_OR_MEMBER),
        category: KeywordKind::EntryPoint,
    },
    KeywordSpec {
        id: KeywordId::Incipit,
        text: "incipit",
        token_kind: Some(TokenKind::Incipit),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::EntryPoint,
    },
    // === Keywords: Endpoint ===
    // WHY: the `@ '<route>'` handler annotation and `answer '<route>' (...)`
    // declaration head own a registry identity apart from the route-expression
    // word so reader packs can spell the two ends differently (en spells the
    // handler `answer` and keeps `call` for the opener). Tokenless
    // (`token_kind: None`): `responsum` is claimed only after `@`
    // (`ANNOTATION_NAME`) or at declaration start before a single-quoted route
    // literal (`DECLARATION_INTRODUCER`), so `answer` / `responsum` remain
    // ordinary identifiers everywhere else.
    KeywordSpec {
        id: KeywordId::Responsum,
        text: "responsum",
        token_kind: None,
        scope: KeywordScope::Contextual(ROUTE_HANDLER_HEAD),
        category: KeywordKind::Endpoint,
    },
    // WHY: `externa` (en `external`) is a postfix modifier on `answer`
    // declarations marking host-answered routes with no Faber body. Tokenless
    // (`token_kind: None`) so `external` / `externa` remain ordinary
    // identifiers everywhere else.
    KeywordSpec {
        id: KeywordId::Externa,
        text: "externa",
        token_kind: None,
        scope: KeywordScope::Contextual(DECLARATION_MARKER),
        category: KeywordKind::Endpoint,
    },
    KeywordSpec {
        id: KeywordId::Aperi,
        text: "aperi",
        token_kind: None,
        scope: KeywordScope::Contextual(ROUTE_EXPRESSION),
        category: KeywordKind::Endpoint,
    },
    KeywordSpec {
        id: KeywordId::Ad,
        text: "ad",
        token_kind: Some(TokenKind::Ad),
        scope: KeywordScope::Contextual(ROUTE_EXPRESSION),
        category: KeywordKind::Endpoint,
    },
    // === Keywords: Misc ===
    KeywordSpec {
        id: KeywordId::Ab,
        text: "ab",
        token_kind: Some(TokenKind::Ab),
        scope: KeywordScope::Contextual(ITERATION_MODE),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Retro,
        text: "retro",
        token_kind: None,
        scope: KeywordScope::Contextual(ITERATION_MODE),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::De,
        text: "de",
        token_kind: Some(TokenKind::De),
        scope: KeywordScope::Contextual(PARAMETER_MODE),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Ex,
        text: "ex",
        token_kind: Some(TokenKind::Ex),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::In,
        text: "in",
        token_kind: Some(TokenKind::In),
        scope: KeywordScope::Contextual(MUT_CELL),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Own,
        text: "own",
        token_kind: Some(TokenKind::Own),
        scope: KeywordScope::Contextual(PARAMETER_MODE),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Copy,
        text: "copy",
        token_kind: Some(TokenKind::Copy),
        scope: KeywordScope::Contextual(PARAMETER_MODE),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Axis,
        text: "axis",
        token_kind: Some(TokenKind::Axis),
        scope: KeywordScope::Contextual(PARAMETER_MODE),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Lege,
        text: "lege",
        token_kind: Some(TokenKind::Lege),
        scope: KeywordScope::Contextual(BUILTIN_CALL),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Lineam,
        text: "lineam",
        token_kind: Some(TokenKind::Lineam),
        scope: KeywordScope::Contextual(BUILTIN_CALL),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Omnia,
        text: "omnia",
        token_kind: Some(TokenKind::Omnia),
        scope: KeywordScope::Contextual(DECLARATION_MARKER_OR_REDUCTION_OPERATOR),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Gregatim,
        text: "gregatim",
        token_kind: Some(TokenKind::Gregatim),
        scope: KeywordScope::Contextual(FAC_MODIFIER),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Idonea,
        text: "idonea",
        token_kind: Some(TokenKind::Idonea),
        scope: KeywordScope::Contextual(FAC_MODIFIER),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Machina,
        text: "machina",
        token_kind: Some(TokenKind::Machina),
        scope: KeywordScope::Contextual(FAC_MODIFIER),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Praefixum,
        text: "praefixum",
        token_kind: Some(TokenKind::Praefixum),
        scope: KeywordScope::Contextual(EXPRESSION_INTRODUCER),
        category: KeywordKind::Misc,
    },
    // `insere` (en `embed`) is claimed in expression-primary position only
    // when directly followed by a string literal, leaving other uses available
    // as identifiers. Lowering, not keyword lookup, decides whether the use is
    // in an allowed compile-time initializer.
    KeywordSpec {
        id: KeywordId::Insere,
        text: "insere",
        token_kind: Some(TokenKind::Insere),
        scope: KeywordScope::Contextual(EXPRESSION_INTRODUCER),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Scriptum,
        text: "scriptum",
        token_kind: Some(TokenKind::Scriptum),
        scope: KeywordScope::Contextual(BUILTIN_CALL),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Sparge,
        text: "sparge",
        token_kind: Some(TokenKind::Sparge),
        scope: KeywordScope::Contextual(SPREAD_EXPRESSION),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        id: KeywordId::Ut,
        text: "ut",
        token_kind: Some(TokenKind::Ut),
        scope: KeywordScope::Contextual(ALIAS_MARKER),
        category: KeywordKind::Misc,
    },
    // `via` introduces a same-line convert hint after a `↦` target type
    // (`x ↦ u32 via hex`) and is also claimed by reduction/scan heads. The
    // owner list keeps these uses contextual instead of reserving the word.
    KeywordSpec {
        id: KeywordId::Via,
        text: "via",
        token_kind: Some(TokenKind::Via),
        scope: KeywordScope::Contextual(CONVERSION_HINT_REDUCTION_SCAN_HEAD),
        category: KeywordKind::Misc,
    },
    // === Keywords: Ranges ===
    KeywordSpec {
        id: KeywordId::Ante,
        text: "ante",
        token_kind: Some(TokenKind::Ante),
        scope: KeywordScope::Contextual(RANGE_OPERATOR),
        category: KeywordKind::Range,
    },
    // `inter` is a retired membership operator (`∈` replaced it). Tokenless: the
    // parser claims it only in operator position, to emit the migration
    // diagnostic; everywhere else the spelling is an ordinary identifier.
    KeywordSpec {
        id: KeywordId::Inter,
        text: "inter",
        token_kind: None,
        scope: KeywordScope::Contextual(RETIRED_MEMBERSHIP),
        category: KeywordKind::Range,
    },
    // `intra` is a retired membership operator (`∈` replaced it). Tokenless: the
    // parser claims it only in operator position, to emit the migration
    // diagnostic; everywhere else the spelling is an ordinary identifier.
    KeywordSpec {
        id: KeywordId::Intra,
        text: "intra",
        token_kind: None,
        scope: KeywordScope::Contextual(RETIRED_MEMBERSHIP),
        category: KeywordKind::Range,
    },
    KeywordSpec {
        id: KeywordId::Per,
        text: "per",
        token_kind: Some(TokenKind::Per),
        scope: KeywordScope::Contextual(RANGE_OPERATOR),
        category: KeywordKind::Range,
    },
    KeywordSpec {
        id: KeywordId::Usque,
        text: "usque",
        token_kind: Some(TokenKind::Usque),
        scope: KeywordScope::Contextual(RANGE_OPERATOR),
        category: KeywordKind::Range,
    },
    // === Keywords: Testing ===
    KeywordSpec {
        id: KeywordId::Erratur,
        text: "erratur",
        token_kind: Some(TokenKind::Erratur),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        id: KeywordId::Fragilis,
        text: "fragilis",
        token_kind: Some(TokenKind::Fragilis),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        id: KeywordId::Futurum,
        text: "futurum",
        token_kind: Some(TokenKind::Futurum),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        id: KeywordId::Metior,
        text: "metior",
        token_kind: Some(TokenKind::Metior),
        scope: KeywordScope::Contextual(TEST_ANNOTATION_NAME),
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        id: KeywordId::Omitte,
        text: "omitte",
        token_kind: Some(TokenKind::Omitte),
        scope: KeywordScope::Contextual(TEST_ANNOTATION_NAME),
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        id: KeywordId::Postpara,
        text: "postpara",
        token_kind: Some(TokenKind::Postpara),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        id: KeywordId::Postparabit,
        text: "postparabit",
        token_kind: Some(TokenKind::Postparabit),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        id: KeywordId::Praepara,
        text: "praepara",
        token_kind: Some(TokenKind::Praepara),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        id: KeywordId::Praeparabit,
        text: "praeparabit",
        token_kind: Some(TokenKind::Praeparabit),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        id: KeywordId::Proba,
        text: "proba",
        token_kind: Some(TokenKind::Proba),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        id: KeywordId::Probandum,
        text: "probandum",
        token_kind: Some(TokenKind::Probandum),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        id: KeywordId::Repete,
        text: "repete",
        token_kind: Some(TokenKind::Repete),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        id: KeywordId::Solum,
        text: "solum",
        token_kind: Some(TokenKind::Solum),
        scope: KeywordScope::Contextual(TEST_ANNOTATION_NAME),
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        id: KeywordId::SolumIn,
        text: "solum_in",
        token_kind: Some(TokenKind::SolumIn),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        id: KeywordId::Tag,
        text: "tag",
        token_kind: Some(TokenKind::Tag),
        scope: KeywordScope::Contextual(TEST_ANNOTATION_NAME),
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        id: KeywordId::Temporis,
        text: "temporis",
        token_kind: Some(TokenKind::Temporis),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    // `nulla` has only the null-value row above; it is not a separate
    // prefix-predicate keyword identity.
    // === Keywords: Annotation ===
    KeywordSpec {
        id: KeywordId::Brevis,
        text: "brevis",
        token_kind: Some(TokenKind::Brevis),
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Binding,
        text: "binding",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Param,
        text: "param",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Allowed,
        text: "allowed",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Methodus,
        text: "methodus",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Template,
        text: "forma",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Route,
        text: "route",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Role,
        text: "role",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Tier,
        text: "tier",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Since,
        text: "since",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Note,
        text: "note",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Replace,
        text: "replace",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Retired,
        text: "retired",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Ratio,
        text: "ratio",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Target,
        text: "target",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Field,
        text: "field",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Json,
        text: "json",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_NAME),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Alias,
        text: "alias",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_NAME),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Contract,
        text: "contract",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_NAME),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::ShaderContract,
        text: "shader_contract",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_NAME),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Meta,
        text: "meta",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_NAME),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Air,
        text: "air",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Mir,
        text: "mir",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::HirDirect,
        text: "hir-direct",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Backward,
        text: "backward",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Ordering,
        text: "ordering",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Closing,
        text: "closing",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Sinking,
        text: "sinking",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::VertexLayout,
        text: "vertex_layout",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Varying,
        text: "varying",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::FragmentOutput,
        text: "fragment_output",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Pipeline,
        text: "pipeline",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::ResourceBinding,
        text: "resource_binding",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::BoundResourceBinding,
        text: "bound_resource_binding",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    // Annotation-contract family word (`@ annotatio { … }` marks a genus as a
    // compile-time annotation contract). Tokenless like `commune`: the parser
    // claims the pack spelling as a raw annotation name and normalizes it to
    // the canonical `annotatio` family, and annotation-owned status seals the
    // Latin spelling out of translated readers (`wrong_locale_annotation`).
    KeywordSpec {
        id: KeywordId::Annotatio,
        text: "annotatio",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_NAME),
        category: KeywordKind::Annotation,
    },
    // CLI metadata families (`@ versio "1.0"`, `@ imperia mount`). Tokenless
    // like `commune`: the pack spelling is claimed as a raw annotation name
    // and normalized to the canonical family; annotation ownership seals the
    // Latin spelling out of translated readers.
    KeywordSpec {
        id: KeywordId::Versio,
        text: "versio",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_NAME),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Imperia,
        text: "imperia",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_NAME),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Cli,
        text: "cli",
        token_kind: Some(TokenKind::Cli),
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    // Shared-field union annotation. Tokenless (lexes as an identifier): the
    // parser claims both locale spellings as raw annotation names and
    // normalizes them to the `commune` family; the registry row exists so
    // reader packs can carry the localized emit surface (en: `shared`)
    // and re-emission projects it back through `contextual_keyword`.
    KeywordSpec {
        id: KeywordId::Commune,
        text: "commune",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_NAME),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Cursor,
        text: "cursor",
        token_kind: Some(TokenKind::Cursor),
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Descriptio,
        text: "descriptio",
        token_kind: Some(TokenKind::Descriptio),
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Futura,
        text: "futura",
        token_kind: Some(TokenKind::Futura),
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Imperium,
        text: "imperium",
        token_kind: Some(TokenKind::Imperium),
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Longum,
        text: "longum",
        token_kind: Some(TokenKind::Longum),
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    // The `@ nucleum` tier words. Claimed only after `@ nucleum` and in a
    // kernel head's signature mode slot, so `relaxed` and `unsafe` stay
    // ordinary identifiers everywhere else.
    KeywordSpec {
        id: KeywordId::Laxus,
        text: "laxus",
        token_kind: Some(TokenKind::Laxus),
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER_OR_KERNEL_MODE),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Intutus,
        text: "intutus",
        token_kind: Some(TokenKind::Intutus),
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER_OR_KERNEL_MODE),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Lane,
        text: "lane",
        token_kind: Some(TokenKind::Lane),
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Operandus,
        text: "operandus",
        token_kind: Some(TokenKind::Operandus),
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Optio,
        text: "optio",
        token_kind: Some(TokenKind::Optio),
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Ubique,
        text: "ubique",
        token_kind: Some(TokenKind::Ubique),
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    // Compiler-owned annotation families that previously lived only as bare
    // identifiers after `@`. Registered so packs can re-spell them (en: kernel,
    // …) while HIR keeps Latin family ids.
    KeywordSpec {
        id: KeywordId::Conversion,
        text: "conversion",
        token_kind: Some(TokenKind::Conversio),
        scope: KeywordScope::Alias {
            canonical: "conversio",
        },
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Conversio,
        text: "conversio",
        token_kind: Some(TokenKind::Conversio),
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    // `nucleum` is shared by the kernel annotation family and declaration
    // heads. The parser distinguishes a head by the following declaration
    // name; the registry only exposes the two possible owners.
    KeywordSpec {
        id: KeywordId::Nucleum,
        text: "nucleum",
        token_kind: Some(TokenKind::Nucleum),
        scope: KeywordScope::Contextual(NUCLEUM_HEAD),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Fragment,
        text: "fragment",
        token_kind: Some(TokenKind::Fragment),
        scope: KeywordScope::Contextual(ANNOTATION_NAME_OR_KERNEL_MODE),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Nondum,
        text: "nondum",
        token_kind: Some(TokenKind::Nondum),
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Verte,
        text: "verte",
        token_kind: Some(TokenKind::Verte),
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Nomen,
        text: "nomen",
        token_kind: Some(TokenKind::Nomen),
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Radix,
        text: "radix",
        token_kind: Some(TokenKind::Radix),
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Faber,
        text: "faber",
        token_kind: Some(TokenKind::Faber),
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Obsoletum,
        text: "obsoletum",
        token_kind: None,
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Permitte,
        text: "permitte",
        token_kind: None,
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        id: KeywordId::Nega,
        text: "nega",
        token_kind: None,
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    // === Keywords: Computational spaces and typed points (contextual, tokenless) ===
    KeywordSpec {
        id: KeywordId::Spatium,
        text: "spatium",
        token_kind: None,
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        id: KeywordId::Punctum,
        text: "punctum",
        token_kind: None,
        scope: KeywordScope::Contextual(TYPE_NAME_OR_CONSTRUCTOR),
        category: KeywordKind::TypeOperation,
    },
    KeywordSpec {
        id: KeywordId::Ager,
        text: "ager",
        token_kind: None,
        scope: KeywordScope::Contextual(TYPE_NAME_OR_CONSTRUCTOR),
        category: KeywordKind::TypeOperation,
    },
    KeywordSpec {
        id: KeywordId::Sine,
        text: "sine",
        token_kind: None,
        scope: KeywordScope::Contextual(SPACE_CONSTRAINT),
        category: KeywordKind::Modifier,
    },
];

/// Borrow all Latin registry rows in deterministic declaration order.
///
/// Includes tokenless, alias, annotation-owned, and test-owned spellings, not
/// just scanner-recorded keyword keys. The slice is process-lifetime immutable
/// data; enumeration neither builds the lookup indexes nor validates the rows.
#[must_use]
pub fn keyword_specs() -> &'static [KeywordSpec] {
    KEYWORD_SPECS
}

/// Borrow all static keyword families in deterministic declaration order.
///
/// Members are Latin registry keys. This returns declarations only; it does not
/// check group structure. No pack data is consulted.
#[must_use]
pub fn keyword_group_specs() -> &'static [KeywordGroupSpec] {
    KEYWORD_GROUP_SPECS
}

/// Lazily build the exact-text index, with expected constant-time lookups thereafter.
///
/// No normalization occurs here. Duplicate texts would silently select the last
/// row; registry tests, rather than this initializer, enforce text uniqueness.
fn keyword_by_text() -> &'static FxHashMap<&'static str, &'static KeywordSpec> {
    static MAP: OnceLock<FxHashMap<&'static str, &'static KeywordSpec>> = OnceLock::new();
    MAP.get_or_init(|| KEYWORD_SPECS.iter().map(|spec| (spec.text, spec)).collect())
}

/// Lazily index token-bearing rows by unit-variant discriminant.
///
/// Keyword identities are unit variants, so discriminant equality is sufficient
/// without requiring `TokenKind: Hash`. Payload-bearing non-keyword tokens have
/// no index entry.
///
/// Shared identities select the last row: canonical `conversio` must follow
/// alias `conversion` so reverse lookup does not suggest the alias.
fn keyword_by_kind() -> &'static FxHashMap<mem::Discriminant<TokenKind>, &'static KeywordSpec> {
    static MAP: OnceLock<FxHashMap<mem::Discriminant<TokenKind>, &'static KeywordSpec>> =
        OnceLock::new();
    MAP.get_or_init(|| {
        KEYWORD_SPECS
            .iter()
            .filter_map(|spec| {
                spec.token_kind
                    .as_ref()
                    .map(|kind| (mem::discriminant(kind), spec))
            })
            .collect()
    })
}

/// Look up a byte-exact Latin registry key, returning immutable process-lifetime metadata.
///
/// `None` means no row, not a tokenless row; tokenless and alias entries are
/// returned normally. No normalization, case folding, locale lookup, or alias
/// redirection occurs. The first query initializes a shared text index.
#[must_use]
pub fn lookup_keyword_spec(text: &str) -> Option<&'static KeywordSpec> {
    keyword_by_text().get(text).copied()
}

/// Look up immutable registry metadata for a typed [`KeywordId`] in O(1) time.
#[must_use]
pub const fn lookup_keyword_spec_by_id(id: KeywordId) -> &'static KeywordSpec {
    &KEYWORD_SPECS[id as usize]
}

/// Return a cloned keyword token identity for an exact Latin registry spelling.
///
/// `None` means either an unknown key or a tokenless row; use
/// [`lookup_keyword_spec`] to distinguish them. Scope is not checked, aliases
/// are not followed, and input is not normalized or localized. This is an
/// identity lookup, not a promise that scanning emits a keyword token.
#[must_use]
pub fn keyword_token_kind(text: &str) -> Option<TokenKind> {
    lookup_keyword_spec(text).and_then(|spec| spec.token_kind.clone())
}

/// Return the registry's preferred Latin spelling for a keyword token identity.
///
/// `None` means no token-bearing row has this discriminant, as with identifiers,
/// punctuation, and literal tokens. Shared identities select the last declared
/// row, so a shared-identity alias does not necessarily round-trip its spelling.
/// No locale projection or alias-chain traversal occurs. The first query
/// initializes a shared discriminant index.
#[must_use]
pub fn keyword_spelling_for_token(kind: &TokenKind) -> Option<&'static str> {
    lookup_keyword_spec_for_token(kind).map(|spec| spec.text)
}

/// Check that each static group is nonempty and names only known registry keys.
///
/// Test-only registry self-check: an empty vector means these structural
/// checks passed, not that a reader pack is complete. Tokenless members are
/// valid. Issues follow group then member declaration order; repeated bad
/// members produce repeated errors. This does not check duplicate
/// groups/members, alias targets, or token identities, and it does not emit
/// diagnostics or load any packs.
#[cfg(test)]
fn validate_keyword_groups() -> Vec<KeywordGroupValidationError> {
    let mut errors = Vec::new();

    for group in KEYWORD_GROUP_SPECS {
        if group.members.is_empty() {
            errors.push(KeywordGroupValidationError::MissingGroupMembers { group: group.id });
            continue;
        }

        for member in group.members {
            if lookup_keyword_spec(member).is_none() {
                errors.push(KeywordGroupValidationError::UnknownMember {
                    group: group.id,
                    key: member.to_string(),
                });
            }
        }
    }

    errors
}

/// Return the preferred Latin spelling if `kind` is permitted in `owner`'s slot.
///
/// `DeclarationName`, `ParameterName`, `MemberIdentifier`, and `BindingTarget`
/// accept every registered token identity, including test-owned and alias rows.
/// Other owners must occur in a contextual row's owner list, or be
/// `AnnotationName` for an annotation-owned row. Test-owned and alias rows have
/// no specialized-owner exemption; shared identities use the last row's scope.
///
/// `None` means the token has no registry row or that the selected row refuses
/// this owner. The query does not accept arbitrary identifier tokens, follow
/// alias metadata, or validate reader-locale spelling. The parser performs those
/// steps separately before using the returned Latin spelling.
#[must_use]
pub fn keyword_allowed_as_ident(owner: KeywordOwner, kind: &TokenKind) -> Option<&'static str> {
    let spec = lookup_keyword_spec_for_token(kind)?;
    keyword_owner_allows_spec(owner, spec).then_some(spec.text)
}

/// Select the last token-bearing row for this discriminant, if registered.
fn lookup_keyword_spec_for_token(kind: &TokenKind) -> Option<&'static KeywordSpec> {
    keyword_by_kind().get(&mem::discriminant(kind)).copied()
}

/// Identify unrestricted name slots without relaxing grammar-owned type positions.
///
/// This exemption is independent of a spelling's owner list, allowing names
/// such as an output keyword to remain usable in declarations and member access.
fn keyword_owner_is_identifier_like(owner: KeywordOwner) -> bool {
    match owner {
        KeywordOwner::DeclarationName
        | KeywordOwner::ParameterName
        | KeywordOwner::MemberIdentifier
        | KeywordOwner::BindingTarget => true,
        KeywordOwner::EntryModifier
        | KeywordOwner::FunctionModifier
        | KeywordOwner::GenusHeader
        | KeywordOwner::GenusMember
        | KeywordOwner::RestPattern
        | KeywordOwner::SpreadExpression
        | KeywordOwner::AnnotationName
        | KeywordOwner::AnnotationModifier
        | KeywordOwner::ImportVisibility
        | KeywordOwner::ImportField
        | KeywordOwner::TypeParameter
        | KeywordOwner::ParameterMode
        | KeywordOwner::AliasMarker
        | KeywordOwner::IterationMode
        | KeywordOwner::CallablePosture
        | KeywordOwner::ControlOperation
        | KeywordOwner::TypeName
        | KeywordOwner::Constructor
        | KeywordOwner::ScribeStatement
        | KeywordOwner::BuiltinCall
        | KeywordOwner::Literal
        | KeywordOwner::Operator
        | KeywordOwner::DeclarationIntroducer
        | KeywordOwner::ControlFlow
        | KeywordOwner::ExpressionIntroducer
        | KeywordOwner::RangeOperator
        | KeywordOwner::RetiredMembership
        | KeywordOwner::RetiredTypeTest
        | KeywordOwner::RetiredDeclaration
        | KeywordOwner::StatementIntroducer
        | KeywordOwner::DeclarationMarker
        | KeywordOwner::DoModifier
        | KeywordOwner::RouteExpression
        | KeywordOwner::ConversionHint
        | KeywordOwner::ConversionPolicy
        | KeywordOwner::TensorMethodPolicy
        | KeywordOwner::MapHead
        | KeywordOwner::ReductionHead
        | KeywordOwner::ReductionOperator
        | KeywordOwner::ReductionGroup
        | KeywordOwner::CoalesceEach
        | KeywordOwner::ScanGroup
        | KeywordOwner::SortHead
        | KeywordOwner::SortDirection
        | KeywordOwner::SortKeyClause
        | KeywordOwner::PairingSeparator
        | KeywordOwner::SpaceConstraint
        | KeywordOwner::CarriedReductionCarry
        | KeywordOwner::CarriedReductionStop
        | KeywordOwner::ScanHead
        | KeywordOwner::ScanTotal
        | KeywordOwner::ScanTotalMode
        | KeywordOwner::ScanOrder
        | KeywordOwner::KernelMode => false,
    }
}

/// Apply name-slot exemptions before specialized scope rules; do not follow aliases.
fn keyword_owner_allows_spec(owner: KeywordOwner, spec: &KeywordSpec) -> bool {
    if keyword_owner_is_identifier_like(owner) {
        return true;
    }
    match spec.scope {
        KeywordScope::Contextual(owners) => owners.contains(&owner),
        KeywordScope::TestOwned | KeywordScope::Alias { .. } => false,
        KeywordScope::Annotation => owner == KeywordOwner::AnnotationName,
    }
}

/// Return whether `text` is a retired NaN value spelling (`nan`, `nonnumerus`, or `нечисло`).
#[must_use]
pub fn is_retired_nan_value_spelling(text: &str) -> bool {
    matches!(text, "nan" | "nonnumerus" | "нечисло")
}

#[cfg(test)]
#[path = "keywords_test.rs"]
mod tests;
