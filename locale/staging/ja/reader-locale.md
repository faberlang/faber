## Conventions (ja — natural technical Japanese)

Japanese has no case, no diacritics and no word spacing, so every translated
row is one uninterrupted token: a Kanji compound (`関数`, `文字列`, `整数`,
`真偽`, `型`), a Kanji stem with Hiragana okurigana (`戻す`, `読む`, `書く`,
`取り込む`, `畳み込み`), a Hiragana function word (`もし`, `間`, `まで`,
`それ以外`), or a full-width Katakana loanword where Japanese engineering has
no other word (`クラス`, `モジュール`, `タプル`, `スレッド`, `テンソル`).
Kanji + Hiragana + Katakana is one writing system (UTS #39 Japanese script
group), so `読み込む` is one script, not a mix.

### Orthography and Unicode

- Scripts: translated rows use only `{Han, Hiragana, Katakana}`. No row mixes
  Latin into a translated word, and no row uses half-width Katakana;
  every Katakana row is full-width, NFKC-stable, and spelled with
  JIS X 0208 characters only. Kanji are Japanese Shinjitai, never
  Chinese-only simplified glyphs: `関数` not `函数`, `変換` not `变换`,
  `継続` not `继续`, and verbs are native Japanese words (`読む`, `戻す`)
  rather than calques of the English surface.
- The row kept in the source spelling is never a half-translation: it is
  either a compiler-owned annotation record key, a shader/pipeline word, a
  term of art, or the `NaN` literal (see "Kept terms" below), exactly as in
  `en`, `zh-Hans`, `zh-Hant` and `fr`.
- Underscores: zero in translated rows. The 9 underscored rows are identity
  rows (`vertex_layout`, `fragment_output`, `resource_binding`,
  `bound_resource_binding`, `shader_contract`, `count_nonzero`, `rms_norm`,
  `layer_norm`, `cross_entropy`). Japanese compounds need no separator:
  `前方一致` (starts-with), `後方一致` (ends-with), `論理積代入`
  (bit-and-assign), `非同期後始末` (async teardown), `環境限定` (only-in).

### Register: how a Japanese engineer says it

- The word translates the concept, not the Latin key or its English gloss:
  `functio` is `関数` (function), `sit` is `変数` (a variable binding),
  `fixum` is `定数` (constant), `varia` is `可変` (mutable), `typus` is
  `型` (type), `discerne` is `照合` (pattern matching), `reducta` is
  `畳み込み` (fold/reduce), `metior` is `計測` (a benchmark measures).
- Part of speech follows the clause position: statement heads are verb
  stems or nouns (`戻す`, `中断`, `継続`, `表示`, `投げる`, `要求`, `拒否`),
  type names are nouns (`文字列`, `約束`, `台帳`), markers after a signature
  are noun compounds (`送出` = can throw, `非同期`, `危険`, `緩和`).
- Standard Japanese engineering terms win over calques: `非推奨`
  (deprecated), `異常終了` (panic), `後始末` (teardown), `偶数丸め`
  (round-half-even), `前方一致`/`後方一致` (starts-/ends-with), `送信`/`受信`
  (send/receive), `台帳` (ledger), `大域` (global), `注釈` (annotation),
  `昇順`/`降順` (ascending/descending), `以上`/`以下`/`超`/`未満`
  (at-least/at-most/greater/less), `論理積`/`論理和` (bitwise and/or),
  `剰余` (modulo), `符号反転` (negate), `補数` (complement).

### Morphology: mutation versus pure value

- A member that mutates its receiver takes the verb stem: `追加` (append),
  `整列` (sort), `入替` (swap), `挿入`, `削除`, `格納`, `反転`.
- A member that returns a new value takes the `済` participle ("done"):
  `追加済` (added), `整列済` (sorted), `拡張済` (expanded), `除算済`,
  `ビット反転済`, mirroring the `sort`/`sorted` and `add`/`added` pairs.
- Conversion members take `化` ("turn into"): `大文字化`, `小文字化`,
  `補数化`. Predicates are plain adjectives or nouns (`有限`, `無限`, `数字`,
  `英字`, `空白`, `大文字`, `小文字`, `一致`, `含む`, `持つ`); the two
  emptiness predicates carry the Japanese question form (`空か` for a stack,
  `空集合か` for a collection) because bare `空` is the null literal.
- Take/first/last are the positional words: `先頭` (take), `先頭要素` (first),
  `末尾` (take_last), `末尾要素` (last); `最初` is the `first` reduce head.

### Distinct spellings for neighbouring roles

- **Null value versus null type:** `nulla` (the null literal) is `空`;
  `nihil` (the null/none type) is `空型`. `vacuum` (void) is `無` and
  `numquam` (never) is `不帰` ("does not return"), so the four empty-ish
  words are `空`, `空型`, `無`, `不帰`, and `vacua` (empty-collection marker)
  is `空集合`.
- `varia` (`可変`, mutable binding) against `in` (`可変参照`, a mutable
  borrow parameter), `de` (`参照`, borrow/from), `own` (`所有`), `copy`
  (`複製`).
- `iace` (`投げる`, throw) against `iacit` (`送出`, the throws marker);
  `errata` (`失敗`, the error channel) against the type `erratum`
  (`誤り`); `cape` (`捕捉`, catch) against `capta` (`捕獲`, the capture
  boundary) against `captura` (`キャプチャ`, the capturing modifier).
- `si`/`sin`/`secus` are `もし`/`違えば`/`それ以外`; the value conditional
  `ubi … ergo … secus …` reads `条件 c ならば a それ以外 b`, so `ubi` is
  `条件` (condition), not a second spelling of `もし`.
- `casu` (`場合`) against `ceterum` (`既定`) in a `照合`; `dum` (`間`, while)
  against `donec` (`まで`, until); `rumpe` (`中断`, break) against `perge`
  (`継続`, continue) against `siste` (`打切`, stop a carried reduction).
- `modulus` is `折り返し` in both `[keywords]` and `[types]` (one policy
  head), `signatus`/`insignatus`/`bits` likewise spell the same word in both
  sections, while `cursor` is `カーソル` as the annotation and `反復子` as
  the iterator type/member.
- `optio`/`optiones` and `imperium`/`imperia` are singular and `群`
  (group): `オプション`/`オプション群`, `コマンド`/`コマンド群`.

### Annotation names

Compiler-owned annotation record keys stay in the source spelling in every
pack and so do here: `@ cli` (`cli`), `@ radix typus`, `@ verte` (`改名`),
`@ ad` (`呼出`), `@ nucleum`, `@ faber obsoletum` (`非推奨`) and
`@ nondum` (`不安定`); their record keys `binding`, `param`,
`allowed`, `methodus`, `forma`, `route`, `role`, `tier`, `since`, `note`,
`replace`, `retired`, `ratio` are identity rows. The translated annotation
heads are `nucleum` = `カーネル` (kernel), `commune` = `共有` (shared),
`annotatio` = `注釈`, `ubique` = `大域` (global), `interna` = `内部`,
`purus` = `純粋`, `generis` = `静的`, `captura` = `キャプチャ`, `immutata`
= `不変` (readonly), `fiet` = `非同期`, `fiunt` = `生成器` (generator),
`idonea` = `適格` (eligible), `versio` = `版`, `nomen` = `名称`,
`descriptio` = `説明`, `brevis`/`longum` = `短`/`長`, `tag` = `タグ`,
`temporis` = `制限時間` (timeout), `permitte`/`nega` = `許可`/`禁止`,
`conversio` = `変換` (the conversion annotation) against `conversion` =
`変換則` (one conversion arm). Visibility is `公開`/`非公開`/`保護`
(`publica`/`privata`/`protecta`) with `visibilitas` = `可視性`.

### Reduction, sort and scan words

- Reduction operators: `summa` = `総和`, `factum` = `総乗` (product),
  `numeratio` = `個数` (count), `maxima`/`minima` = `最大`/`最小`,
  `argmaxima`/`argminima` = `最大位置`/`最小位置` (index of the extreme),
  `quilibet` = `何れか` (any), `prima` = `最初` (first match). The head
  `reducta` is `畳み込み`, the grouped clause `pro` is `毎` (per),
  the carried initializer `fer` is `持越し` (carry-over) and its stop
  statement `siste` is `打切`.
- Sort: `ordinata` = `整列`, `ascendens`/`descendens` = `昇順`/`降順`.
- Prefix-scan mode words (`scan`, `order`, `total`, `inclusive`,
  `exclusive`) keep the source spelling, as every reader pack does.

### Conversion policy words

`via` is `経由` (via). Byte order keeps the abbreviations `le`/`be`; radix
words are the Japanese numeral-base adjectives `十六進`/`二進`/`八進`
(hex/bin/oct) and the type `decimalis` is `十進`; `code` (code point) is
`符号位置`, the JIS term. Rounding uses the floor/ceiling function names
`床`/`天井` (floor/ceil), `切捨` (trunc) and `偶数丸め` (half_even). The
bisect bound policy is `ante` = `排他的` (exclusive) against `usque` =
`包含` (inclusive), with `inferior`/`superior` = `下界`/`上界`. The tensor
method policy words (`interleaved`, `half`, `full`, `causal`) keep the
source spelling.

### Terms of art kept in the source spelling

- `NaN` value literal; `radix`, `faber`; `json`, `regex`, `ascii` types.
- Shader and pipeline vocabulary: `air`, `mir`, `hir-direct`, `backward`,
  `ordering`, `closing`, `sinking`, `vertex_layout`, `varying`,
  `fragment_output`, `pipeline`, `resource_binding`,
  `bound_resource_binding`, `alias`, `contract`, `shader_contract`, `meta`,
  `target`, `field`.
- Standard math and ML function names, kept exactly as in `en` and every
  other reader pack: `sqrt` … `atanh`, `exp2`, `log2`, `expm1`, `log1p`,
  `hypot`, `conj`, `ldexp`, `fma`, `lerp`, `relu`, `sigmoid`, `softmax`,
  `cross_entropy`, `logsumexp`, `matmul`, `mean`, `attention`, `rope`,
  `gelu`, `silu`, `rms_norm`, `layer_norm`, `detach`, `flatten`, `reshape`,
  `gather`, `shape`, `transpose`, `permute`, `normalize`, `rank`, `norm`,
  `swizzle`, `clamp`, `eq` … `aboveeq`, `floor`/`round`/`ceiling`/`truncate`,
  `abs`, `power`, `sign`, `nan`, `argsort`, `topk`, `sincos`, `dot`, `dot4`,
  `cross`, `scaled`, `count_nonzero`, `subset`, `subseteq`, `supset`,
  `supseteq`. The remaining tensor names are ordinary words and are
  translated: `materialize` = `実体化`, `scatter` = `散布`, `formata` =
  `ビュー` (the static view), `applica` = `適用`, `limes` = `境界`.
- Built-in fault family words `ConversioFault`, `IndexFault`, `MapFault`,
  `RangeFault`, `ArithmeticaFault`, and the `cli` annotation key.

### `LOCALE002` and the Chinese packs

`LOCALE002` auto-detection lexes an untagged source once per detectable pack
and counts the distinct declared keyword and type spellings each pack
claims; a candidate wins only when it scores strictly above the baseline
pack, and ties go to the earliest candidate in registry order. A source
that declares `+++ locale = "ja"` is never probed.

- Japanese kana keywords are claimed by `ja` alone: `もし`, `違えば`,
  `それ以外`, `ならば`, `戻す`, `読む`, `書く`, `投げる`, `取り込む`,
  `繰返`, `間`, `まで`, `または`, `かつ`, `何れか`, `全て`, `条件`,
  `大きさ`, `刻み`, and every Katakana row (`クラス`, `モジュール`,
  `テンソル`, `リスト`, `スレッド`). No Chinese pack spells with kana, so
  any real Japanese program separates on its first keyword.
- Identity rows (`air`, `pipeline`, `scan`, …) are the same in every pack, so
  they add one hit to the baseline and to every candidate alike and never
  decide a reading.
- Shinjitai Kanji differ from both Chinese packs by glyph where the word
  is shared: `関数` against `函数`/`函式`, `列挙型` against `枚举`/`列舉`,
  `変数`, `変換`, `継続` (simplified `变`, `换`, `续`).
- Kanji-only rows that coincide with a Chinese spelling are few and are
  never enough to outscore the kana rows: with `zh-Hans`, `列`, `内部`,
  `中断`, `真`, `警告`, `入口`, `行`, `内`, `未来`, `改名`, `名称`,
  `禁止`, `下界`, `上界`, `最大`, `最小`; with `zh-Hant`, `保護`, `公開`,
  `捕捉`, `真`, `警告`, `入口`, `軸`, `行`, `展開`, `準備`, `改名`,
  `禁止`, `最大`, `最小`; with both, the types `整数`, `未知`, `反射`,
  `原子` (and `集合`, `任意` with `zh-Hans`, `飽和`, `頁` with `zh-Hant`).
  `真`/`警告`/`入口`/`行`/`改名`/`禁止`/`最大`/`最小` are the complete
  intersection of all three packs' keyword rows.

## Surface Summary

One line per row, generated from `pack.toml`: key, section, surface.

- row: air - section: keywords - surface: air
- row: mir - section: keywords - surface: mir
- row: hir-direct - section: keywords - surface: hir-direct
- row: backward - section: keywords - surface: backward
- row: ordering - section: keywords - surface: ordering
- row: closing - section: keywords - surface: closing
- row: sinking - section: keywords - surface: sinking
- row: vertex_layout - section: keywords - surface: vertex_layout
- row: varying - section: keywords - surface: varying
- row: fragment_output - section: keywords - surface: fragment_output
- row: pipeline - section: keywords - surface: pipeline
- row: resource_binding - section: keywords - surface: resource_binding
- row: bound_resource_binding - section: keywords - surface: bound_resource_binding
- row: alias - section: keywords - surface: alias
- row: contract - section: keywords - surface: contract
- row: shader_contract - section: keywords - surface: shader_contract
- row: meta - section: keywords - surface: meta
- row: json - section: keywords - surface: json
- row: mapa - section: keywords - surface: 写像
- row: binding - section: keywords - surface: binding
- row: param - section: keywords - surface: param
- row: allowed - section: keywords - surface: allowed
- row: methodus - section: keywords - surface: methodus
- row: forma - section: keywords - surface: forma
- row: route - section: keywords - surface: route
- row: role - section: keywords - surface: role
- row: tier - section: keywords - surface: tier
- row: since - section: keywords - surface: since
- row: note - section: keywords - surface: note
- row: replace - section: keywords - surface: replace
- row: retired - section: keywords - surface: retired
- row: ratio - section: keywords - surface: ratio
- row: discretio - section: keywords - surface: 判別共用体
- row: fixum - section: keywords - surface: 定数
- row: functio - section: keywords - surface: 関数
- row: genus - section: keywords - surface: クラス
- row: implendum - section: keywords - surface: インタフェース
- row: importa - section: keywords - surface: 取り込む
- row: regio - section: keywords - surface: モジュール
- row: modulus - section: keywords - surface: 折り返し
- row: ordo - section: keywords - surface: 列挙型
- row: sit - section: keywords - surface: 変数
- row: typus - section: keywords - surface: 型
- row: schema - section: keywords - surface: スキーマ
- row: columna - section: keywords - surface: 列
- row: varia - section: keywords - surface: 可変
- row: ceteri - section: keywords - surface: 残り
- row: errata - section: keywords - surface: 失敗
- row: exitus - section: keywords - surface: 終了
- row: generis - section: keywords - surface: 静的
- row: iace - section: keywords - surface: 投げる
- row: iacit - section: keywords - surface: 送出
- row: immutata - section: keywords - surface: 不変
- row: interna - section: keywords - surface: 内部
- row: captura - section: keywords - surface: キャプチャ
- row: purus - section: keywords - surface: 純粋
- row: magnitudo - section: keywords - surface: 大きさ
- row: signatus - section: keywords - surface: 符号付
- row: insignatus - section: keywords - surface: 符号無
- row: bits - section: keywords - surface: ビット
- row: verbum - section: keywords - surface: ワード
- row: pagina - section: keywords - surface: ページ
- row: iuncta - section: keywords - surface: タプル
- row: optiones - section: keywords - surface: オプション群
- row: praefixum - section: keywords - surface: コンパイル時
- row: insere - section: keywords - surface: 埋め込み
- row: privata - section: keywords - surface: 非公開
- row: protecta - section: keywords - surface: 保護
- row: publica - section: keywords - surface: 公開
- row: visibilitas - section: keywords - surface: 可視性
- row: sponte - section: keywords - surface: 省略可
- row: casu - section: keywords - surface: 場合
- row: ceterum - section: keywords - surface: 既定
- row: custodi - section: keywords - surface: 見張り
- row: discerne - section: keywords - surface: 照合
- row: donec - section: keywords - surface: まで
- row: dum - section: keywords - surface: 間
- row: elige - section: keywords - surface: 選択
- row: ergo - section: keywords - surface: ならば
- row: fac - section: keywords - surface: 実行
- row: itera - section: keywords - surface: 繰返
- row: apud - section: keywords - surface: 於
- row: secus - section: keywords - surface: それ以外
- row: si - section: keywords - surface: もし
- row: sin - section: keywords - surface: 違えば
- row: ubi - section: keywords - surface: 条件
- row: perge - section: keywords - surface: 継続
- row: redde - section: keywords - surface: 戻す
- row: rumpe - section: keywords - surface: 中断
- row: tacet - section: keywords - surface: 通過
- row: adfirma - section: keywords - surface: 表明
- row: cape - section: keywords - surface: 捕捉
- row: capta - section: keywords - surface: 捕獲
- row: cede - section: keywords - surface: 生成
- row: mori - section: keywords - surface: 異常終了
- row: requirit - section: keywords - surface: 要求
- row: reice - section: keywords - surface: 拒否
- row: clausura - section: keywords - surface: 無名関数
- row: falsum - section: keywords - surface: 偽
- row: nulla - section: keywords - surface: 空
- row: verum - section: keywords - surface: 真
- row: nonnumerus - section: keywords - surface: NaN
- row: aut - section: keywords - surface: または
- row: est - section: keywords - surface: が
- row: et - section: keywords - surface: かつ
- row: non - section: keywords - surface: 否定
- row: vel - section: keywords - surface: 代替
- row: ego - section: keywords - surface: 自己
- row: finge - section: keywords - surface: バリアント
- row: implet - section: keywords - surface: 実装
- row: mone - section: keywords - surface: 警告
- row: nota - section: keywords - surface: 表示
- row: scribe - section: keywords - surface: 書く
- row: vide - section: keywords - surface: デバッグ
- row: argumenta - section: keywords - surface: 引数
- row: incipit - section: keywords - surface: 入口
- row: ad - section: keywords - surface: 呼出
- row: responsum - section: keywords - surface: 応答
- row: fiet - section: keywords - surface: 非同期
- row: fiunt - section: keywords - surface: 生成器
- row: exspecta - section: keywords - surface: 待機
- row: de - section: keywords - surface: 参照
- row: ex - section: keywords - surface: 抽出
- row: in - section: keywords - surface: 可変参照
- row: own - section: keywords - surface: 所有
- row: copy - section: keywords - surface: 複製
- row: axis - section: keywords - surface: 軸
- row: lege - section: keywords - surface: 読む
- row: lineam - section: keywords - surface: 行
- row: omnia - section: keywords - surface: 全
- row: gregatim - section: keywords - surface: 一括
- row: machina - section: keywords - surface: 装置
- row: idonea - section: keywords - surface: 適格
- row: scriptum - section: keywords - surface: 書式
- row: sparge - section: keywords - surface: 展開
- row: ut - section: keywords - surface: 別名
- row: via - section: keywords - surface: 経由
- row: ante - section: keywords - surface: 排他的
- row: inter - section: keywords - surface: 間に
- row: intra - section: keywords - surface: 内
- row: per - section: keywords - surface: 刻み
- row: ab - section: keywords - surface: 範囲
- row: usque - section: keywords - surface: 包含
- row: erratur - section: keywords - surface: 失敗予定
- row: fragilis - section: keywords - surface: 偶発
- row: futurum - section: keywords - surface: 未実装
- row: metior - section: keywords - surface: 計測
- row: omitte - section: keywords - surface: 省略
- row: postpara - section: keywords - surface: 後始末
- row: postparabit - section: keywords - surface: 非同期後始末
- row: praepara - section: keywords - surface: 準備
- row: praeparabit - section: keywords - surface: 非同期準備
- row: proba - section: keywords - surface: 試験
- row: probandum - section: keywords - surface: 試験群
- row: repete - section: keywords - surface: 反復
- row: solum - section: keywords - surface: 限定
- row: solum_in - section: keywords - surface: 環境限定
- row: tag - section: keywords - surface: タグ
- row: temporis - section: keywords - surface: 制限時間
- row: cli - section: keywords - surface: cli
- row: commune - section: keywords - surface: 共有
- row: cursor - section: keywords - surface: カーソル
- row: futura - section: keywords - surface: 未来
- row: imperium - section: keywords - surface: コマンド
- row: operandus - section: keywords - surface: 被演算子
- row: optio - section: keywords - surface: オプション
- row: conversio - section: keywords - surface: 変換
- row: conversion - section: keywords - surface: 変換則
- row: nucleum - section: keywords - surface: カーネル
- row: fragment - section: keywords - surface: 断片
- row: nondum - section: keywords - surface: 不安定
- row: verte - section: keywords - surface: 改名
- row: nomen - section: keywords - surface: 名称
- row: radix - section: keywords - surface: radix
- row: faber - section: keywords - surface: faber
- row: obsoletum - section: keywords - surface: 非推奨
- row: permitte - section: keywords - surface: 許可
- row: nega - section: keywords - surface: 禁止
- row: brevis - section: keywords - surface: 短
- row: descriptio - section: keywords - surface: 説明
- row: longum - section: keywords - surface: 長
- row: lane - section: keywords - surface: レーン
- row: laxus - section: keywords - surface: 緩和
- row: intutus - section: keywords - surface: 危険
- row: ubique - section: keywords - surface: 大域
- row: annotatio - section: keywords - surface: 注釈
- row: target - section: keywords - surface: target
- row: field - section: keywords - surface: field
- row: versio - section: keywords - surface: 版
- row: imperia - section: keywords - surface: コマンド群
- row: vacua - section: keywords - surface: 空集合
- row: reducta - section: keywords - surface: 畳み込み
- row: cum - section: keywords - surface: 共に
- row: fer - section: keywords - surface: 持越し
- row: siste - section: keywords - surface: 打切
- row: pro - section: keywords - surface: 毎
- row: factum - section: keywords - surface: 総乗
- row: numeratio - section: keywords - surface: 個数
- row: quilibet - section: keywords - surface: 何れか
- row: argmaxima - section: keywords - surface: 最大位置
- row: argminima - section: keywords - surface: 最小位置
- row: prima - section: keywords - surface: 最初
- row: singula - section: keywords - surface: 各要素
- row: ordinata - section: keywords - surface: 整列
- row: ascendens - section: keywords - surface: 昇順
- row: descendens - section: keywords - surface: 降順
- row: inferior - section: keywords - surface: 下界
- row: superior - section: keywords - surface: 上界
- row: le - section: keywords - surface: le
- row: be - section: keywords - surface: be
- row: hex - section: keywords - surface: 十六進
- row: bin - section: keywords - surface: 二進
- row: oct - section: keywords - surface: 八進
- row: code - section: keywords - surface: 符号位置
- row: floor - section: keywords - surface: 床
- row: ceil - section: keywords - surface: 天井
- row: trunc - section: keywords - surface: 切捨
- row: half_even - section: keywords - surface: 偶数丸め
- row: interleaved - section: keywords - surface: interleaved
- row: half - section: keywords - surface: half
- row: full - section: keywords - surface: full
- row: causal - section: keywords - surface: causal
- row: scan - section: keywords - surface: scan
- row: scan_order - section: keywords - surface: order
- row: scan_total - section: keywords - surface: total
- row: scan_inclusive - section: keywords - surface: inclusive
- row: scan_exclusive - section: keywords - surface: exclusive
- row: summa - section: keywords - surface: 総和
- row: filum - section: keywords - surface: スレッド
- row: maxima - section: keywords - surface: 最大
- row: minima - section: keywords - surface: 最小

- row: decimalis - section: types - surface: 十進
- row: signatus - section: types - surface: 符号付
- row: insignatus - section: types - surface: 符号無
- row: bits - section: types - surface: ビット
- row: ConversioFault - section: types - surface: ConversioFault
- row: IndexFault - section: types - surface: IndexFault
- row: MapFault - section: types - surface: MapFault
- row: RangeFault - section: types - surface: RangeFault
- row: ArithmeticaFault - section: types - surface: ArithmeticaFault
- row: ascii - section: types - surface: ascii
- row: textus - section: types - surface: 文字列
- row: numerus - section: types - surface: 整数
- row: modulus - section: types - surface: 折り返し
- row: saturatus - section: types - surface: 飽和
- row: exactus - section: types - surface: 厳密
- row: fractus - section: types - surface: 浮動小数
- row: bivalens - section: types - surface: 真偽
- row: nihil - section: types - surface: 空型
- row: vacuum - section: types - surface: 無
- row: numquam - section: types - surface: 不帰
- row: ignotum - section: types - surface: 未知
- row: clampa - section: types - surface: クランプ
- row: reflexa - section: types - surface: 反射
- row: involuta - section: types - surface: 循環
- row: littera - section: types - surface: 文字
- row: regex - section: types - surface: regex
- row: json - section: types - surface: json
- row: valor - section: types - surface: 動的値
- row: instans - section: types - surface: 瞬間
- row: objectum - section: types - surface: オブジェクト
- row: quidlibet - section: types - surface: 任意
- row: lista - section: types - surface: リスト
- row: tabula - section: types - surface: 辞書
- row: tabulae - section: types - surface: 台帳
- row: copia - section: types - surface: 集合
- row: promissum - section: types - surface: 約束
- row: cursor - section: types - surface: 反復子
- row: queue - section: types - surface: キュー
- row: heap - section: types - surface: ヒープ
- row: stack - section: types - surface: スタック
- row: tensor - section: types - surface: テンソル
- row: vector - section: types - surface: ベクトル
- row: matrix - section: types - surface: 行列
- row: sparsa - section: types - surface: 疎
- row: atomic - section: types - surface: 原子
- row: intervallum - section: types - surface: 区間
- row: filtrum - section: types - surface: フィルタ
- row: series - section: types - surface: 系列
- row: census - section: types - surface: 集計
- row: ratio - section: types - surface: 記録
- row: verba - section: types - surface: 単語
- row: paginae - section: types - surface: 頁
- row: complexus - section: types - surface: 複素数
- row: sermo - section: types - surface: チャネル
- row: scrinium - section: types - surface: フレーム
- row: trapped - section: types - surface: 捕獲済
- row: erratum - section: types - surface: 誤り
- row: meus - section: types - surface: 送信
- row: tuus - section: types - surface: 受信

- row: detach - section: intrinsics - surface: detach
- row: inice - section: intrinsics - surface: 押入
- row: exime - section: intrinsics - surface: 取出
- row: inspice - section: intrinsics - surface: 覗見
- row: inanis - section: intrinsics - surface: 空か
- row: scatter - section: intrinsics - surface: 散布
- row: biseca - section: intrinsics - surface: 二分
- row: positio - section: intrinsics - surface: 位置
- row: dot4 - section: intrinsics - surface: dot4
- row: scaled - section: intrinsics - surface: scaled
- row: argsort - section: intrinsics - surface: argsort
- row: topk - section: intrinsics - surface: topk
- row: sincos - section: intrinsics - surface: sincos
- row: finite - section: intrinsics - surface: 有限
- row: infinite - section: intrinsics - surface: 無限
- row: nan - section: intrinsics - surface: nan
- row: digit - section: intrinsics - surface: 数字
- row: letter - section: intrinsics - surface: 英字
- row: space - section: intrinsics - surface: 空白
- row: upper - section: intrinsics - surface: 大文字
- row: lower - section: intrinsics - surface: 小文字
- row: control - section: intrinsics - surface: 制御文字
- row: ascii - section: intrinsics - surface: アスキー
- row: compare_exchange - section: intrinsics - surface: 比較交換
- row: exchange - section: intrinsics - surface: 交換
- row: load - section: intrinsics - surface: 読込
- row: store - section: intrinsics - surface: 書込
- row: accipe - section: intrinsics - surface: 取得
- row: fini - section: intrinsics - surface: 完了
- row: exhauri - section: intrinsics - surface: 枯渇
- row: apud - section: intrinsics - surface: 要素
- row: addita - section: intrinsics - surface: 追加済
- row: appende - section: intrinsics - surface: 末尾追加
- row: argmaxima - section: intrinsics - surface: 最大位置
- row: argminima - section: intrinsics - surface: 最小位置
- row: commuta - section: intrinsics - surface: 入替
- row: continet - section: intrinsics - surface: 含む
- row: cumulata - section: intrinsics - surface: 累積
- row: decapita - section: intrinsics - surface: 先頭除去
- row: extende - section: intrinsics - surface: 拡張
- row: filtrata - section: intrinsics - surface: 濾過
- row: immerge - section: intrinsics - surface: 浸入
- row: inversa - section: intrinsics - surface: 反転
- row: insere - section: intrinsics - surface: 挿入
- row: conglutina - section: intrinsics - surface: 結合
- row: inverte - section: intrinsics - surface: 逆順
- row: longitudo - section: intrinsics - surface: 長さ
- row: mappata - section: intrinsics - surface: 対応付
- row: omissa - section: intrinsics - surface: 跳越
- row: omnia - section: intrinsics - surface: 全て
- row: ordina - section: intrinsics - surface: 整列
- row: ordinata - section: intrinsics - surface: 整列済
- row: prima - section: intrinsics - surface: 先頭
- row: primus - section: intrinsics - surface: 先頭要素
- row: quilibet - section: intrinsics - surface: 何れか
- row: reducta - section: intrinsics - surface: 畳み込み
- row: reperta - section: intrinsics - surface: 検索
- row: reperi - section: intrinsics - surface: 検索
- row: detrahe - section: intrinsics - surface: 末尾除去
- row: sectio - section: intrinsics - surface: 切片
- row: summa - section: intrinsics - surface: 合計
- row: ultima - section: intrinsics - surface: 末尾
- row: ultimus - section: intrinsics - surface: 末尾要素
- row: vacua - section: intrinsics - surface: 空集合か
- row: claves - section: intrinsics - surface: 鍵一覧
- row: dele - section: intrinsics - surface: 削除
- row: habet - section: intrinsics - surface: 持つ
- row: pone - section: intrinsics - surface: 格納
- row: valores - section: intrinsics - surface: 値一覧
- row: adde - section: intrinsics - surface: 追加
- row: differentia - section: intrinsics - surface: 差集合
- row: intersectio - section: intrinsics - surface: 積集合
- row: subset - section: intrinsics - surface: subset
- row: subseteq - section: intrinsics - surface: subseteq
- row: supset - section: intrinsics - surface: supset
- row: supseteq - section: intrinsics - surface: supseteq
- row: symmetrica - section: intrinsics - surface: 対称差
- row: unio - section: intrinsics - surface: 和集合
- row: cursor - section: intrinsics - surface: 反復子
- row: divide - section: intrinsics - surface: 分割
- row: finis - section: intrinsics - surface: 後方一致
- row: initium - section: intrinsics - surface: 前方一致
- row: maiuscula - section: intrinsics - surface: 大文字化
- row: minuscula - section: intrinsics - surface: 小文字化
- row: muta - section: intrinsics - surface: 置換
- row: recide - section: intrinsics - surface: 空白除去
- row: abs - section: intrinsics - surface: abs
- row: alterna - section: intrinsics - surface: ビット反転
- row: alternata - section: intrinsics - surface: ビット反転済
- row: complementa - section: intrinsics - surface: 補数化
- row: complementata - section: intrinsics - surface: 補数済
- row: coniuncta - section: intrinsics - surface: 論理積
- row: coniunge - section: intrinsics - surface: 論理積代入
- row: disiuncta - section: intrinsics - surface: 論理和
- row: disiunge - section: intrinsics - surface: 論理和代入
- row: dextra - section: intrinsics - surface: 右シフト
- row: dextrata - section: intrinsics - surface: 右シフト済
- row: divida - section: intrinsics - surface: 除算
- row: divisa - section: intrinsics - surface: 除算済
- row: maior - section: intrinsics - surface: 超
- row: maxime - section: intrinsics - surface: 以上
- row: maximus - section: intrinsics - surface: 最大値
- row: minime - section: intrinsics - surface: 以下
- row: minimus - section: intrinsics - surface: 最小値
- row: minor - section: intrinsics - surface: 未満
- row: modula - section: intrinsics - surface: 剰余代入
- row: modulata - section: intrinsics - surface: 剰余
- row: multiplica - section: intrinsics - surface: 乗算
- row: multiplicata - section: intrinsics - surface: 乗算済
- row: nega - section: intrinsics - surface: 符号反転
- row: negativa - section: intrinsics - surface: 符号反転済
- row: power - section: intrinsics - surface: power
- row: sign - section: intrinsics - surface: sign
- row: sinistra - section: intrinsics - surface: 左シフト
- row: sinistrata - section: intrinsics - surface: 左シフト済
- row: subtrahe - section: intrinsics - surface: 減算
- row: subtracta - section: intrinsics - surface: 減算済
- row: approximata - section: intrinsics - surface: 近似
- row: floor - section: intrinsics - surface: floor
- row: round - section: intrinsics - surface: round
- row: ceiling - section: intrinsics - surface: ceiling
- row: truncate - section: intrinsics - surface: truncate
- row: densata - section: intrinsics - surface: 密化
- row: shape - section: intrinsics - surface: shape
- row: count_nonzero - section: intrinsics - surface: count_nonzero
- row: ponde - section: intrinsics - surface: 設定
- row: reshape - section: intrinsics - surface: reshape
- row: addita_bias - section: intrinsics - surface: バイアス加算
- row: matmul - section: intrinsics - surface: matmul
- row: mean - section: intrinsics - surface: mean
- row: maxima - section: intrinsics - surface: 軸最大
- row: minima - section: intrinsics - surface: 軸最小
- row: reple - section: intrinsics - surface: 充填
- row: crea - section: intrinsics - surface: 作成
- row: flatten - section: intrinsics - surface: flatten
- row: gather - section: intrinsics - surface: gather
- row: rms_norm - section: intrinsics - surface: rms_norm
- row: attention - section: intrinsics - surface: attention
- row: rope - section: intrinsics - surface: rope
- row: gelu - section: intrinsics - surface: gelu
- row: silu - section: intrinsics - surface: silu
- row: sqrt - section: intrinsics - surface: sqrt
- row: cbrt - section: intrinsics - surface: cbrt
- row: exp - section: intrinsics - surface: exp
- row: ln - section: intrinsics - surface: ln
- row: log10 - section: intrinsics - surface: log10
- row: sin - section: intrinsics - surface: sin
- row: cos - section: intrinsics - surface: cos
- row: tan - section: intrinsics - surface: tan
- row: asin - section: intrinsics - surface: asin
- row: acos - section: intrinsics - surface: acos
- row: atan - section: intrinsics - surface: atan
- row: sinh - section: intrinsics - surface: sinh
- row: cosh - section: intrinsics - surface: cosh
- row: tanh - section: intrinsics - surface: tanh
- row: sigmoid - section: intrinsics - surface: sigmoid
- row: rsqrt - section: intrinsics - surface: rsqrt
- row: asinh - section: intrinsics - surface: asinh
- row: acosh - section: intrinsics - surface: acosh
- row: atanh - section: intrinsics - surface: atanh
- row: atan2 - section: intrinsics - surface: atan2
- row: exp2 - section: intrinsics - surface: exp2
- row: log2 - section: intrinsics - surface: log2
- row: expm1 - section: intrinsics - surface: expm1
- row: log1p - section: intrinsics - surface: log1p
- row: hypot - section: intrinsics - surface: hypot
- row: conj - section: intrinsics - surface: conj
- row: ldexp - section: intrinsics - surface: ldexp
- row: fma - section: intrinsics - surface: fma
- row: lerp - section: intrinsics - surface: lerp
- row: relu - section: intrinsics - surface: relu
- row: cross_entropy - section: intrinsics - surface: cross_entropy
- row: logsumexp - section: intrinsics - surface: logsumexp
- row: softmax - section: intrinsics - surface: softmax
- row: eq - section: intrinsics - surface: eq
- row: neq - section: intrinsics - surface: neq
- row: below - section: intrinsics - surface: below
- row: beloweq - section: intrinsics - surface: beloweq
- row: above - section: intrinsics - surface: above
- row: aboveeq - section: intrinsics - surface: aboveeq
- row: transpose - section: intrinsics - surface: transpose
- row: permute - section: intrinsics - surface: permute
- row: expande - section: intrinsics - surface: 拡張済
- row: disloco - section: intrinsics - surface: 平行移動
- row: limes - section: intrinsics - surface: 境界
- row: layer_norm - section: intrinsics - surface: layer_norm
- row: materialize - section: intrinsics - surface: 実体化
- row: formata - section: intrinsics - surface: ビュー
- row: applica - section: intrinsics - surface: 適用
- row: dot - section: intrinsics - surface: dot
- row: cross - section: intrinsics - surface: cross
- row: normalize - section: intrinsics - surface: normalize
- row: rank - section: intrinsics - surface: rank
- row: norm - section: intrinsics - surface: norm
- row: swizzle - section: intrinsics - surface: swizzle
- row: clamp - section: intrinsics - surface: clamp
- row: inter - section: intrinsics - surface: 重なり
- row: union - section: intrinsics - surface: 和集合
- row: consentit - section: intrinsics - surface: 一致
- row: inventa - section: intrinsics - surface: 検索
- row: collecta - section: intrinsics - surface: 全検索
- row: inventum - section: intrinsics - surface: 該当部分
- row: principium - section: intrinsics - surface: 始端
- row: terminus - section: intrinsics - surface: 終端
- row: coetus - section: intrinsics - surface: グループ化
- row: nominatus - section: intrinsics - surface: 名前付きグループ
- row: munita - section: intrinsics - surface: エスケープ
