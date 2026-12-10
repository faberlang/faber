# Faber Language Specification

This file is generated from `grammar/sources/source.fg`, its `sidecar.en.toml` and its `prose.en.md`, and
`grammar/sources/glossary.ru.toml` and `locale/ru/pack.toml`; edit those, not this file (`scripta/check-grammar` fails on drift).
Production IDs are the grammar's stable snake_case spine and their
anchors are derived from those IDs.

## Grammar {#grammar}

The grammar below is the identity rendering of the validated source. Normative detail is kept in `prose.en.md` beside this file and rendered as documentation; the source remains the syntax authority.

```ebnf
# [001] fab_file
fab_file ::= frontmatter program file_section* | toml_section? file_section* faber_section file_section* | program file_section* | faber_test_section file_section* | toml_section? file_section* faber_section file_section* faber_test_section file_section* | toml_section? file_section* faber_test_section file_section* faber_section file_section* | frontmatter faber_test_section file_section* | program file_section* faber_test_section file_section* | faber_test_section file_section* faber_section file_section* | toml_section? file_section* sexp_ir_section file_section*
# [002] frontmatter
frontmatter ::= FRONTMATTER_DELIMITER NEWLINE TOML_LINES FRONTMATTER_DELIMITER NEWLINE?
# [003] toml_section
toml_section ::= TOML_MARKER NEWLINE TOML_LINES
# [004] faber_section
faber_section ::= FABER_MARKER NEWLINE program
# [005] faber_test_section
faber_test_section ::= FABER_TEST_MARKER NEWLINE statement*
# [006] file_section
file_section ::= stream_section | sexp_ir_section | latex_explain_section | lean_section
# [007] stream_section
stream_section ::= STREAM_MARKER NEWLINE STREAM_LINES
# [008] program
program ::= regio_decl? statement*
# [009] regio_decl
regio_decl ::= annotation* 'модуль' IDENTIFIER
# [010] statement
statement ::= annotation* statement_core | kernel_decl | ad_handler_decl | nondum_functio_decl
# [011] ad_handler_decl
ad_handler_decl ::= annotation* ad_annotation annotation* functio_decl
# [012] nondum_functio_decl
nondum_functio_decl ::= annotation* nondum_annotation annotation* 'функция' IDENTIFIER generic_params? '(' param_list ')' func_modifier* callable_posture? return_clause? alternate_exit_clause?
# [013] statement_core
statement_core ::= importa_decl | binding_decl | functio_decl | genus_decl | implendum_decl | typus_decl | ordo_decl | discretio_decl | schema_decl | si_stmt | dum_stmt | itera_stmt | elige_stmt | discerne_stmt | custodi_stmt | fac_stmt | redde_stmt | exspecta_stmt | cede_stmt | rumpe_stmt | perge_stmt | tacet_stmt | siste_stmt | iace_stmt | adfirma_stmt | requirit_stmt | reice_stmt | nota_stmt | incipit_stmt | ex_stmt | probandum_decl | proba_stmt | block_stmt | inc_dec_stmt | expr_stmt
# [014] binding_decl
binding_decl ::= fixum_decl | varia_decl | sit_decl | ref_decl | array_destruct | object_destruct
# [015] expr_stmt
expr_stmt ::= expression
# [016] block_stmt
block_stmt ::= '{' statement* '}'
# [017] const_init
const_init ::= insere_expr | expression
# [018] insere_expr
insere_expr ::= 'встрой' STRING
# [019] name_slot
name_slot ::= IDENTIFIER | '?'
# [020] fixum_decl
fixum_decl ::= ('константа' 'размер' IDENTIFIER '=' NATURAL) | ('константа' type_annotation IDENTIFIER '=' const_init)
# [021] varia_decl
varia_decl ::= 'изменяемый' type_annotation IDENTIFIER (('←' (value_marker? expression | await_rhs)) | (('↤' | '↞') (assignment | await_rhs) via_clause? inline_default?) | ('↢' expression))?
# [022] sit_decl
sit_decl ::= ('пусть' 'размер' name_slot '←' expression) | ('пусть' type_annotation name_slot (('←' (value_marker? expression | await_rhs)) | (('↤' | '↞') (assignment | await_rhs) via_clause? inline_default?) | ('↢' expression))?)
# [023] ref_decl
ref_decl ::= 'ссылка' concrete_type IDENTIFIER '←' expression
# [024] array_destruct
array_destruct ::= ('пусть' | 'изменяемый') array_pattern ('←' (expression | await_rhs))
# [025] object_destruct
object_destruct ::= ('пусть' | 'изменяемый') object_pattern ('←' (expression | await_rhs))
# [026] functio_decl
functio_decl ::= 'функция' IDENTIFIER generic_params? '(' param_list ')' func_modifier* callable_posture? return_clause? alternate_exit_clause? statement_body
# [027] kernel_decl
kernel_decl ::= annotation* 'ядро' IDENTIFIER generic_params? '(' param_list ')' func_modifier* kernel_mode? return_clause? alternate_exit_clause? statement_body
# [028] kernel_mode
kernel_mode ::= 'ослабленный' | 'небезопасный'
# [029] param_list
param_list ::= (parameter (',' parameter)*)?
# [030] generic_params
generic_params ::= '<' (type_param_list (',' size_param_list)? (',' policy_param_list)? | size_param_list (',' policy_param_list)? | policy_param_list) '>'
# [031] type_param_list
type_param_list ::= generic_param (',' generic_param)*
# [032] size_param_list
size_param_list ::= size_param (',' size_param)*
# [033] policy_param_list
policy_param_list ::= policy_param (',' policy_param)*
# [034] generic_param
generic_param ::= float_param | decimal_param | signed_param | unsigned_param | bits_param | word_param | page_param | IDENTIFIER generic_bound? generic_type_default?
# [035] float_param
float_param ::= 'вещественное' IDENTIFIER generic_type_default?
# [036] decimal_param
decimal_param ::= 'десятичное' IDENTIFIER generic_type_default?
# [037] signed_param
signed_param ::= 'знаковый' IDENTIFIER generic_type_default?
# [038] unsigned_param
unsigned_param ::= 'беззнаковый' IDENTIFIER generic_type_default?
# [039] bits_param
bits_param ::= 'биты' IDENTIFIER generic_type_default?
# [040] word_param
word_param ::= 'слово' IDENTIFIER generic_type_default?
# [041] page_param
page_param ::= 'страница' IDENTIFIER generic_type_default?
# [042] size_param
size_param ::= 'размер' IDENTIFIER generic_size_default?
# [043] policy_param
policy_param ::= 'через' IDENTIFIER generic_policy_domain? generic_policy_default?
# [044] generic_policy_domain
generic_policy_domain ::= '∈' (IDENTIFIER | '[' IDENTIFIER (',' IDENTIFIER)* ']')
# [045] generic_policy_default
generic_policy_default ::= '=' IDENTIFIER
# [046] generic_bound
generic_bound ::= 'реализует' contract_ref ('∩' contract_ref)*
# [047] contract_ref
contract_ref ::= IDENTIFIER ('<' type_annotation (',' type_annotation)* '>')?
# [048] generic_type_default
generic_type_default ::= '=' type_annotation
# [049] generic_size_default
generic_size_default ::= '=' NATURAL
# [050] call_type_args
call_type_args ::= '<' call_type_arg (',' call_type_arg)* '>'
# [051] call_type_arg
call_type_arg ::= policy_arg | type_annotation | call_size_arg
# [052] policy_arg
policy_arg ::= 'через' (IDENTIFIER | '_')
# [053] call_size_arg
call_size_arg ::= NATURAL dimension_tail? | IDENTIFIER dimension_tail | spelled_lift | '[' figura_list? ']'
# [054] dimension_tail
dimension_tail ::= ('/' NATURAL)+ (('+' | '-') NATURAL)* | (('+' | '-') NATURAL)+
# [055] parameter
parameter ::= 'остаток'? 'ось'? type_annotation name_slot ('как' IDENTIFIER)? ('либо' expression)?
# [056] func_modifier
func_modifier ::= 'аргументы' IDENTIFIER | 'ошибки' IDENTIFIER | 'выход' (IDENTIFIER | NATURAL) | 'статический' | 'неизменяемый' | 'бросает' | 'параметры' IDENTIFIER | 'чистый'
# [057] callable_purity
callable_purity ::= ('захват' | 'статический' | 'неизменяемый' | 'чистый')+
# [058] callable_posture
callable_posture ::= ('асинхронный' 'генератор'?) | 'генератор'
# [059] return_clause
return_clause ::= '→' type_annotation
# [060] alternate_exit_clause
alternate_exit_clause ::= '⇥' type_annotation
# [061] ergo_joint
ergo_joint ::= 'тогда'
# [062] clausura_joint
clausura_joint ::= '∴'
# [063] clausura_expr
clausura_expr ::= compact_clausura_expr | clausura_legacy_expr
# [064] compact_clausura_expr
compact_clausura_expr ::= clausura_signature clausura_joint (expression | fac_block)
# [065] clausura_signature
clausura_signature ::= (clausura_param | '(' clausura_params? ')') callable_purity? return_clause? alternate_exit_clause?
# [066] fac_block
fac_block ::= 'делай' fac_modifier* block_stmt cape_clause?
# [067] clausura_legacy_expr
clausura_legacy_expr ::= 'лямбда' clausura_params? callable_purity? ('→' type_annotation)? (':' expression | block_stmt)
# [068] clausura_params
clausura_params ::= clausura_param (',' clausura_param)*
# [069] clausura_param
clausura_param ::= type_annotation name_slot
# [070] genus_decl
genus_decl ::= 'класс' IDENTIFIER generic_params? ('реализует' contract_ref ((',' | '∩') contract_ref)*)? '{' genus_member* '}'
# [071] genus_member
genus_member ::= annotation* (genus_field_decl | functio_method_decl) | kernel_decl | nondum_method_decl
# [072] nondum_method_decl
nondum_method_decl ::= annotation* nondum_annotation annotation* 'функция' IDENTIFIER generic_params? '(' param_list ')' func_modifier* callable_posture? return_clause? alternate_exit_clause?
# [073] genus_field_decl
genus_field_decl ::= (('пусть' | 'изменяемый') type_annotation IDENTIFIER 'опциональный'? ('=' const_init)?) | genus_const_decl | 'константа' 'размер' IDENTIFIER '=' const_init
# [074] genus_const_decl
genus_const_decl ::= 'константа' type_annotation IDENTIFIER '=' const_init
# [075] field_decl
field_decl ::= (('пусть' | 'изменяемый')? type_annotation IDENTIFIER 'опциональный'? ('=' const_init)?) | genus_const_decl
# [076] functio_method_decl
functio_method_decl ::= 'функция' IDENTIFIER generic_params? '(' param_list ')' func_modifier* callable_posture? return_clause? alternate_exit_clause? statement_body
# [077] annotation
annotation ::= nucleum_annotation | faber_annotation | radix_annotation | braced_annotation | annotation_sugar
# [078] annotation_name
annotation_name ::= ANNOTATION_NAME | 'фрагмент'
# [079] braced_annotation
braced_annotation ::= '@' annotation_name '{' annotation_field_list? '}'
# [080] annotation_field_list
annotation_field_list ::= annotation_field (',' annotation_field)*
# [081] annotation_field
annotation_field ::= ANNOTATION_FIELD_NAME '=' (expression | concrete_type)
# [082] annotation_sugar
annotation_sugar ::= '@' annotation_name NON_NEWLINE_TOKEN* NEWLINE
# [083] nucleum_annotation
nucleum_annotation ::= nucleum_sugar | nucleum_braced
# [084] nucleum_sugar
nucleum_sugar ::= '@' 'ядро' nucleum_modifier? NEWLINE
# [085] nucleum_braced
nucleum_braced ::= '@' 'ядро' '{' '}'
# [086] nucleum_modifier
nucleum_modifier ::= nucleum_tier
# [087] nucleum_tier
nucleum_tier ::= 'ослабленный' | 'небезопасный'
# [088] faber_annotation
faber_annotation ::= '@' 'фабер' faber_directive NEWLINE
# [089] faber_directive
faber_directive ::= faber_deprecated_directive | faber_diagnostic_directive | radix_directive
# [090] faber_deprecated_directive
faber_deprecated_directive ::= 'устарело' (STRING STRING? | '{' annotation_field_list? '}')?
# [091] faber_diagnostic_directive
faber_diagnostic_directive ::= ('разреши' | 'предупреди' | 'запрети') '(' faber_diagnostic_target (',' faber_diagnostic_target)* ')'
# [092] faber_diagnostic_target
faber_diagnostic_target ::= IDENTIFIER ('-' IDENTIFIER)*
# [093] radix_annotation
radix_annotation ::= '@' 'радикс' radix_directive NEWLINE
# [094] radix_directive
radix_directive ::= 'lane' STRING | 'backward' STRING | 'contract' STRING | 'тип' IDENTIFIER 'изменяемый' concrete_type+
# [095] ad_annotation
ad_annotation ::= '@' 'ответ' ASCII_STRING NEWLINE
# [096] nondum_annotation
nondum_annotation ::= '@' 'нестабильный' NON_NEWLINE_TOKEN* NEWLINE | '@' 'нестабильный' '{' annotation_field_list? '}'
# [097] implendum_decl
implendum_decl ::= 'интерфейс' IDENTIFIER generic_params? '{' (implendum_size_decl | implendum_method_decl)* '}'
# [098] implendum_size_decl
implendum_size_decl ::= annotation* 'константа' 'размер' IDENTIFIER
# [099] implendum_method_decl
implendum_method_decl ::= annotation* 'функция' IDENTIFIER '(' param_list ')' func_modifier* callable_posture? return_clause? alternate_exit_clause?
# [100] typus_decl
typus_decl ::= 'тип' IDENTIFIER generic_params? '=' type_annotation
# [101] ordo_decl
ordo_decl ::= 'перечисление' IDENTIFIER '{' enum_member (',' enum_member)* '}'
# [102] enum_member
enum_member ::= annotation* IDENTIFIER ('=' ('-'? NUMBER | STRING))?
# [103] discretio_decl
discretio_decl ::= 'объединение' IDENTIFIER generic_params? '{' union_fields? variant (',' variant)* '}'
# [104] union_fields
union_fields ::= annotation+ field_decl union_member*
# [105] union_member
union_member ::= annotation* field_decl
# [106] variant
variant ::= annotation* IDENTIFIER ('{' variant_fields '}')?
# [107] variant_fields
variant_fields ::= (type_annotation IDENTIFIER)*
# [108] schema_decl
schema_decl ::= 'схема' IDENTIFIER '{' (schema_column (NEWLINE schema_column)*)? '}'
# [109] schema_column
schema_column ::= 'столбец' type_annotation IDENTIFIER (':' IDENTIFIER)?
# [110] importa_decl
importa_decl ::= importa_record | importa_sugar
# [111] importa_record
importa_record ::= 'импорт' '{' import_field_list '}'
# [112] import_field_list
import_field_list ::= import_field (',' import_field)*
# [113] import_field
import_field ::= ex_field | visibilitas_field | nomen_field | ut_field | omnia_field
# [114] ex_field
ex_field ::= 'из' '=' STRING
# [115] visibilitas_field
visibilitas_field ::= 'видимость' '=' publica
# [116] nomen_field
nomen_field ::= 'имя' '=' IDENTIFIER
# [117] ut_field
ut_field ::= 'как' '=' IDENTIFIER
# [118] omnia_field
omnia_field ::= 'все' '=' IDENTIFIER
# [119] importa_sugar
importa_sugar ::= 'импорт' 'из' STRING publica? (named_import | wildcard_import | selective_import)? | 'импорт' import_target STRING publica? (named_import | wildcard_import | selective_import)?
# [120] import_target
import_target ::= IDENTIFIER
# [121] publica
publica ::= 'публичный'
# [122] named_import
named_import ::= 'пусть' IDENTIFIER | IDENTIFIER ('как' IDENTIFIER)?
# [123] wildcard_import
wildcard_import ::= '*' 'как' IDENTIFIER
# [124] selective_import
selective_import ::= 'пусть' object_pattern | 'константа' import_value_binding (',' import_value_binding)*
# [125] import_value_binding
import_value_binding ::= IDENTIFIER ('как' IDENTIFIER)?
# [126] type_annotation
type_annotation ::= union_hole_type | concrete_type
# [127] concrete_type
concrete_type ::= intersection_type ('∪' intersection_type)*
# [128] union_hole_type
union_hole_type ::= ('ссылка' | 'изменяемый' | 'владение' | 'копия')? '∪'
# [129] intersection_type
intersection_type ::= owned_type ('∩' owned_type)*
# [130] owned_type
owned_type ::= ('ссылка' | 'изменяемый' | 'владение' | 'копия')? base_type
# [131] base_type
base_type ::= hole_type | function_type | param_int_type | param_float_type | param_decimal_type | param_bits_type | bounded_text_type | width_type_sugar | ratio_type | failable_promissum_type | qualified_type type_arguments?
# [132] param_int_type
param_int_type ::= ('знаковый' | 'беззнаковый') '[' figura ']'
# [133] param_float_type
param_float_type ::= 'вещественное' '[' figura ',' figura (',' figura)? ']'
# [134] param_decimal_type
param_decimal_type ::= 'десятичное' '[' figura (',' figura)? ']'
# [135] param_bits_type
param_bits_type ::= 'биты' '[' figura ']'
# [136] bounded_text_type
bounded_text_type ::= IDENTIFIER '[' figura ']'
# [137] failable_promissum_type
failable_promissum_type ::= IDENTIFIER '<' type_annotation alternate_exit_clause '>'
# [138] ratio_type
ratio_type ::= 'запись' '<' ('*' | labeled_type_argument (',' labeled_type_argument)*) '>'
# [139] hole_type
hole_type ::= '_'
# [140] qualified_type
qualified_type ::= type_head ('.' IDENTIFIER)*
# [141] type_head
type_head ::= IDENTIFIER | 'циклический'
# [142] type_arguments
type_arguments ::= '<' type_argument (',' type_argument)* '>'
# [143] type_argument
type_argument ::= labeled_type_argument | policy_arg | range_argument | sized_range_argument | spelled_lift | type_annotation | NATURAL | shape_suffix
# [144] labeled_type_argument
labeled_type_argument ::= IDENTIFIER ':' type_annotation
# [145] range_argument
range_argument ::= range_bound range_glyph range_bound
# [146] sized_range_argument
sized_range_argument ::= 'размер' range_argument
# [147] range_glyph
range_glyph ::= '‥' | '…'
# [148] range_bound
range_bound ::= '-'? NATURAL | '-'? NUMBER | '-'? '∞' | 'размер'? IDENTIFIER (('+' | '-') NATURAL)?
# [149] width_type_sugar
width_type_sugar ::= WIDTH_MARKER | COMPLEX_WIDTH_SUGAR | LISTA_WIDTH_SUGAR | (TENSOR_WIDTH_SUGAR | SPARSA_WIDTH_SUGAR | VECTOR_WIDTH_SUGAR) shape_suffix? | MATRIX_WIDTH_SUGAR shape_suffix
# [150] shape_suffix
shape_suffix ::= '[' figura_list? ']'
# [151] figura
figura ::= spelled_lift | figura_product (('+' | '-') figura_product)*
# [152] spelled_lift
spelled_lift ::= 'размер' lift_extent
# [153] lift_extent
lift_extent ::= '_' | NATURAL | '-' NATURAL | '(' figura ')' | IDENTIFIER | '[' figura_list? ']'
# [154] figura_product
figura_product ::= figura_primary ('/' NATURAL)*
# [155] figura_primary
figura_primary ::= '_' | NATURAL | IDENTIFIER | '[' figura_list? ']' | '(' figura ')'
# [156] figura_list
figura_list ::= (figura | range_argument) (',' (figura | range_argument))*
# [157] function_type
function_type ::= '(' type_list? ')' callable_purity? '→' type_annotation alternate_exit_clause?
# [158] type_list
type_list ::= type_annotation (',' type_annotation)*
# [159] si_stmt
si_stmt ::= 'если' si_tail
# [160] si_tail
si_tail ::= expression arm ('иначе_если' si_tail | secus_clause)?
# [161] secus_clause
secus_clause ::= 'иначе' else_arm
# [162] statement_body
statement_body ::= block_stmt | ergo_joint statement | '∴' expression
# [163] arm
arm ::= statement_body cape_clause?
# [164] else_arm
else_arm ::= statement_body cape_clause?
# [165] dum_stmt
dum_stmt ::= 'пока' expression statement_body cape_clause?
# [166] itera_stmt
itera_stmt ::= 'для' (itera_clause (',' itera_clause)* | 'ссылка' expression) apud_clause? filum_clause? (('изменяемый' | 'пусть') itera_binding)? (('пока' | 'до') expression)? ('если' expression)? statement_body cape_clause?
# [167] itera_clause
itera_clause ::= ('из' | 'диапазон') expression ('с' expression)* | implied_range ('с' (implied_range | expression))* | unbounded_range
# [168] implied_range
implied_range ::= ('исключая' | 'включая') additive_expr ('шаг' additive_expr)?
# [169] unbounded_range
unbounded_range ::= '∞' ('шаг' additive_expr)?
# [170] itera_binding
itera_binding ::= array_pattern | object_pattern | name_slot conversio_expr? (('с' name_slot conversio_expr?) | (',' name_slot conversio_expr?))*
# [171] apud_clause
apud_clause ::= 'при' '[' IDENTIFIER (',' IDENTIFIER)* ']'
# [172] elige_stmt
elige_stmt ::= 'выбери' expression '{' casu_elige_clause* ceterum_clause? '}' cape_clause?
# [173] casu_elige_clause
casu_elige_clause ::= 'случай' expression (',' expression)* statement_body
# [174] ceterum_clause
ceterum_clause ::= 'прочее' statement_body
# [175] discerne_stmt
discerne_stmt ::= 'сопоставь' 'все'? discriminants '{' casu_variant_clause* ceterum_clause? '}'
# [176] discriminants
discriminants ::= subject_path ('с' subject_path)*
# [177] subject_path
subject_path ::= IDENTIFIER ('.' IDENTIFIER)*
# [178] casu_variant_clause
casu_variant_clause ::= 'случай' patterns statement_body
# [179] patterns
patterns ::= pattern ('с' pattern)*
# [180] pattern
pattern ::= pattern_atom ('или' pattern_atom)*
# [181] pattern_atom
pattern_atom ::= '_' | negated_number | literal | type_pattern | (IDENTIFIER ut_pattern?)
# [182] negated_number
negated_number ::= '-' NUMBER
# [183] type_pattern
type_pattern ::= IDENTIFIER type_arguments? ut_pattern?
# [184] ut_pattern
ut_pattern ::= ('как' IDENTIFIER) | (('пусть' | 'изменяемый') pattern_binding (',' pattern_binding)*)
# [185] pattern_binding
pattern_binding ::= (IDENTIFIER ('как' IDENTIFIER)?) | '?'
# [186] custodi_stmt
custodi_stmt ::= 'огради' '{' si_guard_clause+ '}'
# [187] si_guard_clause
si_guard_clause ::= 'если' expression statement_body
# [188] ex_stmt
ex_stmt ::= 'из' expression ('пусть' | 'изменяемый') extract_fields
# [189] extract_fields
extract_fields ::= extract_field (',' extract_field)* (',' ceteri_field)? | ceteri_field
# [190] extract_field
extract_field ::= IDENTIFIER ('как' IDENTIFIER)?
# [191] ceteri_field
ceteri_field ::= 'остаток' IDENTIFIER
# [192] redde_stmt
redde_stmt ::= 'верни' ('поток' expression? | 'жди' expression | expression?)
# [193] exspecta_stmt
exspecta_stmt ::= 'жди' expression
# [194] await_rhs
await_rhs ::= 'жди' expression
# [195] cede_stmt
cede_stmt ::= 'уступи' ('жди' expression | expression)
# [196] rumpe_stmt
rumpe_stmt ::= 'прерви'
# [197] perge_stmt
perge_stmt ::= 'продолжи'
# [198] tacet_stmt
tacet_stmt ::= 'бездействие'
# [199] siste_stmt
siste_stmt ::= 'стоп'
# [200] iace_stmt
iace_stmt ::= iace_expr | iace_guarded_expr
# [201] iace_expr
iace_expr ::= ('брось' | 'паника') expression
# [202] iace_guarded_expr
iace_guarded_expr ::= ('брось' | 'паника') expression NO_NEWLINE 'если' expression
# [203] cape_clause
cape_clause ::= 'поймай' IDENTIFIER block_stmt
# [204] adfirma_stmt
adfirma_stmt ::= 'утверди' expression ('паника' expression)?
# [205] requirit_stmt
requirit_stmt ::= 'требуй' expression 'брось' expression
# [206] reice_stmt
reice_stmt ::= 'отклони' expression 'брось' expression
# [207] expression
expression ::= assignment
# [208] transfer
transfer ::= ternary ('⇇' ternary)?
# [209] value_marker
value_marker ::= 'владение' | 'копия'
# [210] assignment
assignment ::= transfer ('←' ('копия'? assignment | await_rhs) | ('↤' | '↞') (assignment | await_rhs) via_clause? inline_default?)?
# [211] inc_dec_stmt
inc_dec_stmt ::= place ('↑' | '↓')
# [212] place
place ::= call_expr
# [213] ternary
ternary ::= 'когда' aut_expr 'тогда' expression 'иначе' ternary | aut_expr ('✓' expression '✗' ternary)?
# [214] aut_expr
aut_expr ::= et_expr (('или') et_expr)*
# [215] et_expr
et_expr ::= equality (('и') equality)*
# [216] equality
equality ::= comparison equality_tail*
# [217] equality_tail
equality_tail ::= ('≡' | '≢' | '≅' | '≇' | '≈' | '≉') comparison | ('⊨' | '⊭') type_annotation
# [218] comparison
comparison ::= format_expr (('≺' | '≻' | '≼' | '≽' | '∈' | '∉' | '⊂' | '⊆' | '⊃' | '⊇' | '⊏' | '⊑' | '⊐' | '⊒') format_expr)*
# [219] format_expr
format_expr ::= bitwise_or_expr ('¶' STRING)?
# [220] bitwise_or_expr
bitwise_or_expr ::= bitwise_xor_expr ('∨' bitwise_xor_expr)*
# [221] bitwise_xor_expr
bitwise_xor_expr ::= bitwise_and_expr ('⊻' bitwise_and_expr)*
# [222] bitwise_and_expr
bitwise_and_expr ::= shift_expr ('∧' shift_expr)*
# [223] shift_expr
shift_expr ::= range_expr (('⇐' | '⇒') range_expr)*
# [224] range_expr
range_expr ::= additive_expr range_tail?
# [225] range_tail
range_tail ::= ('‥' | '…') additive_expr ('шаг' additive_expr)?
# [226] additive_expr
additive_expr ::= multiplicative_expr (('+' | '-' | '⊔' | '⊓') multiplicative_expr)*
# [227] multiplicative_expr
multiplicative_expr ::= vel_expr (('*' | '/' | '÷' | '%' | '⋅' | '×' | '⊗' | '⊙' | '⊘') vel_expr)*
# [228] vel_expr
vel_expr ::= unary_expr (('либо' | '⁇') 'каждый'? vel_rhs)*
# [229] vel_rhs
vel_rhs ::= unary_expr vel_range_tail?
# [230] vel_range_tail
vel_range_tail ::= ('‥' | '…') unary_expr ('шаг' unary_expr)?
# [231] unary_expr
unary_expr ::= ('-' | '∼' | '¬' | '√' | '∛' | '∜' | MATH_WORD) unary_expr | rounding_expr | finge_expr | cast_expr
# [232] rounding_expr
rounding_expr ::= '⌊' expression ('⌋' | '⌉') | '⌈' expression '⌉'
# [233] gradient_expr
gradient_expr ::= call_expr ('∇' gradient_selection?)?
# [234] gradient_selection
gradient_selection ::= '[' gradient_place (',' gradient_place)* ']'
# [235] gradient_place
gradient_place ::= expression
# [236] cast_expr
cast_expr ::= gradient_expr ('∷' type_annotation | conversio_expr | '↠' type_annotation via_clause? inline_default?)* inline_default?
# [237] conversio_expr
conversio_expr ::= conversio_tail
# [238] conversio_tail
conversio_tail ::= '↦' type_annotation via_clause? inline_default?
# [239] via_clause
via_clause ::= 'через' IDENTIFIER
# [240] inline_default
inline_default ::= '⊥' unary_expr
# [241] call_expr
call_expr ::= primary (call_suffix | member_suffix | transpose_suffix | imaginary_suffix | optional_suffix | non_null_suffix)*
# [242] call_suffix
call_suffix ::= call_type_args? '(' argument_list ')'
# [243] member_suffix
member_suffix ::= '.' IDENTIFIER | '[' expression ']'
# [244] transpose_suffix
transpose_suffix ::= '⊺'
# [245] imaginary_suffix
imaginary_suffix ::= 'ⅈ'
# [246] optional_suffix
optional_suffix ::= '?' IDENTIFIER | '?[' expression ']' | '?(' argument_list ')'
# [247] non_null_suffix
non_null_suffix ::= '!' IDENTIFIER | '![' expression ']' | '!(' argument_list ')'
# [248] argument_list
argument_list ::= (argument (',' argument)*)?
# [249] argument
argument ::= template_argument | (call_marker | 'ось')? 'раскрой'? expression
# [250] call_marker
call_marker ::= 'ссылка' | 'изменяемый' | 'владение' | 'копия'
# [251] template_argument
template_argument ::= 'раскрой'? IDENTIFIER ':' expression
# [252] literal
literal ::= NUMBER | STRING | ASCII_STRING | BACKTICK_STRING | OCTETI_STRING | 'истина' | 'ложь' | 'нуль' | '∞' | 'NaN' | 'π'
# [253] regex_literal
regex_literal ::= REGEX_TYPE_WORD REGEX_BODY | '_' REGEX_BODY
# [254] primary
primary ::= IDENTIFIER | literal | regex_literal | 'сам' | array_literal | json_literal | typed_constructor | iuncta_expr | ad_expr | clausura_expr | praefixum_expr | scriptum_expr | lege_expr | reducta_expr | carried_reducta_expr | mapa_expr | scan_expr | sort_expr | capta_expr | '(' expression ')'
# [255] ad_expr
ad_expr ::= 'вызов' ASCII_STRING ad_opener?
# [256] ad_opener
ad_opener ::= '(' expression ')'
# [257] array_literal
array_literal ::= '[' array_element_list? ']'
# [258] array_element_list
array_element_list ::= array_element (',' array_element)*
# [259] array_element
array_element ::= argument | '_'
# [260] iuncta_expr
iuncta_expr ::= 'кортеж' type_arguments '[' argument_list? ']'
# [261] json_literal
json_literal ::= '{' (json_member (',' json_member)*)? '}'
# [262] json_member
json_member ::= STRING ':' json_value
# [263] typed_constructor
typed_constructor ::= (type_annotation | hole_type) ('{' field_list? '}' construction_source? | json_literal) | '{' field_list '}' construction_source? | type_annotation '[' array_element_list? ']'
# [264] field_list
field_list ::= field_init (',' field_init)*
# [265] field_init
field_init ::= (field_key ('←' | '=') expression) | (field_key '↤' expression via_clause? inline_default?) | IDENTIFIER
# [266] field_key
field_key ::= IDENTIFIER | STRING | '[' expression ']'
# [267] construction_source
construction_source ::= 'из' call_expr
# [268] json_value
json_value ::= json_object | json_array | json_string | json_number | 'true' | 'false' | 'null'
# [269] json_object
json_object ::= '{' (json_member (',' json_member)*)? '}'
# [270] json_array
json_array ::= '[' (json_value (',' json_value)*)? ']'
# [271] json_string
json_string ::= STRING
# [272] json_number
json_number ::= NUMBER
# [273] finge_expr
finge_expr ::= 'вариант' qualified_ident ('{' field_list? '}')? ('∷' type_annotation)?
# [274] qualified_ident
qualified_ident ::= IDENTIFIER ('.' IDENTIFIER)*
# [275] praefixum_expr
praefixum_expr ::= 'предвычисление' block_stmt
# [276] scriptum_expr
scriptum_expr ::= 'формат' '(' STRING (',' expression)* ')'
# [277] lege_expr
lege_expr ::= 'читай' 'строка'?
# [278] mapa_expr
mapa_expr ::= 'отображение' 'из' equality ('и' equality)* apud_clause? ('пусть' IDENTIFIER ('и' IDENTIFIER)*)? ('→' type_annotation)? block_stmt
# [279] reducta_head
reducta_head ::= 'свертка' 'через' reducta_op | '∑' | '∏' | '∀' | '∃'
# [280] reducta_expr
reducta_expr ::= reducta_head ('из' reducta_source | implied_range_tight) ('с' reducta_source)* apud_clause? reducta_group? (filum_clause? reducta_body)?
# [281] reducta_op
reducta_op ::= 'сумма' | 'произведение' | 'макс' | 'мин' | 'аргмакс' | 'аргмин' | 'все' | 'любой' | 'счет' | 'первый' | IDENTIFIER
# [282] reducta_source
reducta_source ::= vel_rhs | implied_range_tight
# [283] implied_range_tight
implied_range_tight ::= ('исключая' | 'включая') unary_expr ('шаг' unary_expr)?
# [284] reducta_group
reducta_group ::= 'на' (group_key | '[' expression (',' expression)* ']')
# [285] group_key
group_key ::= unary_expr
# [286] reducta_body
reducta_body ::= ('пусть' | 'изменяемый') IDENTIFIER conversio_expr? ('с' IDENTIFIER conversio_expr?)* ('если' expression)* (block_stmt | '∴' expression)
# [287] carried_reducta_expr
carried_reducta_expr ::= 'свертка' (itera_clause (',' itera_clause)* | 'ссылка' expression) apud_clause? 'перенос' expression 'как' IDENTIFIER (('изменяемый' | 'пусть') itera_binding)? ('если' expression)* (block_stmt | '∴' expression)
# [288] scan_expr
scan_expr ::= 'скан' 'через' scan_op ('итог' ('включая' | 'исключая'))? 'из' expression apud_clause scan_group? scan_order_clause? filum_clause 'пусть' IDENTIFIER conversio_tail? (block_stmt | '∴' expression)
# [289] scan_op
scan_op ::= 'сумма' | 'произведение' | 'макс' | 'мин' | 'аргмакс' | 'аргмин' | 'первый' | 'все' | 'любой' | 'счет' | IDENTIFIER
# [290] scan_group
scan_group ::= 'на' expression
# [291] scan_order_clause
scan_order_clause ::= 'порядок' ('возрастание' | 'убывание')
# [292] sort_expr
sort_expr ::= 'сортировка' 'через' sort_direction ('из' | 'ссылка') expression sort_body?
# [293] sort_direction
sort_direction ::= 'возрастание' | 'убывание' | IDENTIFIER
# [294] sort_body
sort_body ::= ('пусть' | 'изменяемый') IDENTIFIER (block_stmt | '∴' expression)
# [295] filum_clause
filum_clause ::= 'поток' ('lane' | 'group' | 'ordered')
# [296] capta_expr
capta_expr ::= 'перехвати' block_stmt
# [297] object_pattern
object_pattern ::= '{' pattern_property (',' pattern_property)* '}'
# [298] pattern_property
pattern_property ::= 'остаток'? IDENTIFIER ('как' IDENTIFIER)?
# [299] array_pattern
array_pattern ::= '[' array_pattern_element (',' array_pattern_element)* ']'
# [300] array_pattern_element
array_pattern_element ::= '?' | 'остаток'? name_slot
# [301] nota_stmt
nota_stmt ::= ('печатай' | 'отладь' | 'предупреди' | 'пиши') expression (',' expression)*
# [302] entry_header
entry_header ::= ('аргументы' IDENTIFIER)? 'асинхронный'? ('выход' expression)?
# [303] incipit_stmt
incipit_stmt ::= 'начало' entry_header block_stmt
# [304] probandum_decl
probandum_decl ::= 'опиши' STRING proba_modifier* '{' probandum_body '}'
# [305] probandum_body
probandum_body ::= (praepara_block | probandum_decl | proba_stmt)*
# [306] proba_stmt
proba_stmt ::= 'тест' STRING proba_modifier* block_stmt
# [307] proba_modifier
proba_modifier ::= 'откажет' | 'пропусти' STRING | 'предстоит' STRING | 'только' | 'метка' STRING | 'таймаут' NATURAL | 'замер' | 'повтори' NATURAL | 'хрупкий' NATURAL | 'исключительно' STRING
# [308] praepara_block
praepara_block ::= ('подготовка' | 'подготовит' | 'очистка' | 'очистит') 'все'? 'асинхронный'? block_stmt
# [309] fac_stmt
fac_stmt ::= 'делай' fac_modifier* block_stmt cape_clause? ('пока' expression)?
# [310] fac_modifier
fac_modifier ::= 'все' | 'пакетно' | 'устройство' | 'пригодный' | 'чистый' | 'неизменяемый' | 'статический'
# [311] sexp_ir_section
sexp_ir_section ::= (SEXP_HIR_MARKER | SEXP_MIR_MARKER | SEXP_KIR_MARKER) NEWLINE SEXP_IR_LINES
# [312] latex_explain_section
latex_explain_section ::= LATEX_EXPLAIN_MARKER NEWLINE LATEX_EXPLAIN_LINES
# [313] lean_section
lean_section ::= (LEAN_MODEL_MARKER | LEAN_PROOF_MARKER) NEWLINE LEAN_LINES
# [314] IDENTIFIER
IDENTIFIER ::=
# [315] MATH_WORD
MATH_WORD ::=
# [316] NUMBER
NUMBER ::=
# [317] NATURAL
NATURAL ::=
# [318] STRING
STRING ::=
# [319] ASCII_STRING
ASCII_STRING ::=
# [320] BACKTICK_STRING
BACKTICK_STRING ::=
# [321] OCTETI_STRING
OCTETI_STRING ::=
# [322] REGEX_TYPE_WORD
REGEX_TYPE_WORD ::=
# [323] REGEX_BODY
REGEX_BODY ::=
# [324] NEWLINE
NEWLINE ::=
# [325] WIDTH_MARKER
WIDTH_MARKER ::=
# [326] COMPLEX_WIDTH_SUGAR
COMPLEX_WIDTH_SUGAR ::=
# [327] LISTA_WIDTH_SUGAR
LISTA_WIDTH_SUGAR ::=
# [328] TENSOR_WIDTH_SUGAR
TENSOR_WIDTH_SUGAR ::=
# [329] SPARSA_WIDTH_SUGAR
SPARSA_WIDTH_SUGAR ::=
# [330] VECTOR_WIDTH_SUGAR
VECTOR_WIDTH_SUGAR ::=
# [331] MATRIX_WIDTH_SUGAR
MATRIX_WIDTH_SUGAR ::=
# [332] FRONTMATTER_DELIMITER
FRONTMATTER_DELIMITER ::=
# [333] TOML_LINES
TOML_LINES ::=
# [334] TOML_MARKER
TOML_MARKER ::=
# [335] FABER_MARKER
FABER_MARKER ::=
# [336] FABER_TEST_MARKER
FABER_TEST_MARKER ::=
# [337] STREAM_MARKER
STREAM_MARKER ::=
# [338] STREAM_LINES
STREAM_LINES ::=
# [339] LATEX_EXPLAIN_MARKER
LATEX_EXPLAIN_MARKER ::=
# [340] LATEX_EXPLAIN_LINES
LATEX_EXPLAIN_LINES ::=
# [341] SEXP_HIR_MARKER
SEXP_HIR_MARKER ::=
# [342] SEXP_MIR_MARKER
SEXP_MIR_MARKER ::=
# [343] SEXP_KIR_MARKER
SEXP_KIR_MARKER ::=
# [344] SEXP_IR_LINES
SEXP_IR_LINES ::=
# [345] LEAN_MODEL_MARKER
LEAN_MODEL_MARKER ::=
# [346] LEAN_PROOF_MARKER
LEAN_PROOF_MARKER ::=
# [347] LEAN_LINES
LEAN_LINES ::=
# [348] ANNOTATION_NAME
ANNOTATION_NAME ::=
# [349] ANNOTATION_FIELD_NAME
ANNOTATION_FIELD_NAME ::=
# [350] NON_NEWLINE_TOKEN
NON_NEWLINE_TOKEN ::=
# [351] NO_NEWLINE
NO_NEWLINE ::=
```

## Production Index {#production-index}

| ID | Anchor | Status |
|---|---|---|
| [`IDENTIFIER`](#identifier) | #identifier | capture-pending |
| [`MATH_WORD`](#math-word) | #math-word | capture-pending |
| [`NUMBER`](#number) | #number | capture-pending |
| [`NATURAL`](#natural) | #natural | capture-pending |
| [`STRING`](#string) | #string | capture-pending |
| [`ASCII_STRING`](#ascii-string) | #ascii-string | capture-pending |
| [`BACKTICK_STRING`](#backtick-string) | #backtick-string | capture-pending |
| [`OCTETI_STRING`](#octeti-string) | #octeti-string | capture-pending |
| [`REGEX_TYPE_WORD`](#regex-type-word) | #regex-type-word | capture-pending |
| [`REGEX_BODY`](#regex-body) | #regex-body | capture-pending |
| [`NEWLINE`](#newline) | #newline | capture-pending |
| [`WIDTH_MARKER`](#width-marker) | #width-marker | capture-pending |
| [`COMPLEX_WIDTH_SUGAR`](#complex-width-sugar) | #complex-width-sugar | capture-pending |
| [`LISTA_WIDTH_SUGAR`](#lista-width-sugar) | #lista-width-sugar | capture-pending |
| [`TENSOR_WIDTH_SUGAR`](#tensor-width-sugar) | #tensor-width-sugar | capture-pending |
| [`SPARSA_WIDTH_SUGAR`](#sparsa-width-sugar) | #sparsa-width-sugar | capture-pending |
| [`VECTOR_WIDTH_SUGAR`](#vector-width-sugar) | #vector-width-sugar | capture-pending |
| [`MATRIX_WIDTH_SUGAR`](#matrix-width-sugar) | #matrix-width-sugar | capture-pending |
| [`FRONTMATTER_DELIMITER`](#frontmatter-delimiter) | #frontmatter-delimiter | capture-pending |
| [`TOML_LINES`](#toml-lines) | #toml-lines | capture-pending |
| [`TOML_MARKER`](#toml-marker) | #toml-marker | capture-pending |
| [`FABER_MARKER`](#faber-marker) | #faber-marker | capture-pending |
| [`FABER_TEST_MARKER`](#faber-test-marker) | #faber-test-marker | capture-pending |
| [`STREAM_MARKER`](#stream-marker) | #stream-marker | capture-pending |
| [`STREAM_LINES`](#stream-lines) | #stream-lines | capture-pending |
| [`LATEX_EXPLAIN_MARKER`](#latex-explain-marker) | #latex-explain-marker | capture-pending |
| [`LATEX_EXPLAIN_LINES`](#latex-explain-lines) | #latex-explain-lines | capture-pending |
| [`SEXP_HIR_MARKER`](#sexp-hir-marker) | #sexp-hir-marker | capture-pending |
| [`SEXP_MIR_MARKER`](#sexp-mir-marker) | #sexp-mir-marker | capture-pending |
| [`SEXP_KIR_MARKER`](#sexp-kir-marker) | #sexp-kir-marker | capture-pending |
| [`SEXP_IR_LINES`](#sexp-ir-lines) | #sexp-ir-lines | capture-pending |
| [`LEAN_MODEL_MARKER`](#lean-model-marker) | #lean-model-marker | capture-pending |
| [`LEAN_PROOF_MARKER`](#lean-proof-marker) | #lean-proof-marker | capture-pending |
| [`LEAN_LINES`](#lean-lines) | #lean-lines | capture-pending |
| [`ANNOTATION_NAME`](#annotation-name) | #annotation-name | capture-pending |
| [`ANNOTATION_FIELD_NAME`](#annotation-field-name) | #annotation-field-name | capture-pending |
| [`NON_NEWLINE_TOKEN`](#non-newline-token) | #non-newline-token | capture-pending |
| [`NO_NEWLINE`](#no-newline) | #no-newline | capture-pending |
| [`fab_file`](#fab-file) | #fab-file | live |
| [`frontmatter`](#frontmatter) | #frontmatter | live |
| [`toml_section`](#toml-section) | #toml-section | live |
| [`faber_section`](#faber-section) | #faber-section | live |
| [`faber_test_section`](#faber-test-section) | #faber-test-section | live |
| [`file_section`](#file-section) | #file-section | live |
| [`stream_section`](#stream-section) | #stream-section | live |
| [`program`](#program) | #program | live |
| [`regio_decl`](#regio-decl) | #regio-decl | live |
| [`statement`](#statement) | #statement | live |
| [`ad_handler_decl`](#ad-handler-decl) | #ad-handler-decl | live |
| [`nondum_functio_decl`](#nondum-functio-decl) | #nondum-functio-decl | live |
| [`statement_core`](#statement-core) | #statement-core | live |
| [`binding_decl`](#binding-decl) | #binding-decl | live |
| [`expr_stmt`](#expr-stmt) | #expr-stmt | live |
| [`block_stmt`](#block-stmt) | #block-stmt | live |
| [`const_init`](#const-init) | #const-init | live |
| [`insere_expr`](#insere-expr) | #insere-expr | live |
| [`name_slot`](#name-slot) | #name-slot | live |
| [`fixum_decl`](#fixum-decl) | #fixum-decl | live |
| [`varia_decl`](#varia-decl) | #varia-decl | live |
| [`sit_decl`](#sit-decl) | #sit-decl | live |
| [`ref_decl`](#ref-decl) | #ref-decl | live |
| [`array_destruct`](#array-destruct) | #array-destruct | live |
| [`object_destruct`](#object-destruct) | #object-destruct | live |
| [`functio_decl`](#functio-decl) | #functio-decl | live |
| [`kernel_decl`](#kernel-decl) | #kernel-decl | live |
| [`kernel_mode`](#kernel-mode) | #kernel-mode | live |
| [`param_list`](#param-list) | #param-list | live |
| [`generic_params`](#generic-params) | #generic-params | live |
| [`type_param_list`](#type-param-list) | #type-param-list | live |
| [`size_param_list`](#size-param-list) | #size-param-list | live |
| [`policy_param_list`](#policy-param-list) | #policy-param-list | live |
| [`generic_param`](#generic-param) | #generic-param | live |
| [`float_param`](#float-param) | #float-param | live |
| [`decimal_param`](#decimal-param) | #decimal-param | live |
| [`signed_param`](#signed-param) | #signed-param | live |
| [`unsigned_param`](#unsigned-param) | #unsigned-param | live |
| [`bits_param`](#bits-param) | #bits-param | live |
| [`word_param`](#word-param) | #word-param | live |
| [`page_param`](#page-param) | #page-param | live |
| [`size_param`](#size-param) | #size-param | live |
| [`policy_param`](#policy-param) | #policy-param | live |
| [`generic_policy_domain`](#generic-policy-domain) | #generic-policy-domain | live |
| [`generic_policy_default`](#generic-policy-default) | #generic-policy-default | live |
| [`generic_bound`](#generic-bound) | #generic-bound | live |
| [`contract_ref`](#contract-ref) | #contract-ref | live |
| [`generic_type_default`](#generic-type-default) | #generic-type-default | live |
| [`generic_size_default`](#generic-size-default) | #generic-size-default | live |
| [`call_type_args`](#call-type-args) | #call-type-args | live |
| [`call_type_arg`](#call-type-arg) | #call-type-arg | live |
| [`policy_arg`](#policy-arg) | #policy-arg | live |
| [`call_size_arg`](#call-size-arg) | #call-size-arg | live |
| [`dimension_tail`](#dimension-tail) | #dimension-tail | live |
| [`parameter`](#parameter) | #parameter | live |
| [`func_modifier`](#func-modifier) | #func-modifier | live |
| [`callable_purity`](#callable-purity) | #callable-purity | live |
| [`callable_posture`](#callable-posture) | #callable-posture | live |
| [`return_clause`](#return-clause) | #return-clause | live |
| [`alternate_exit_clause`](#alternate-exit-clause) | #alternate-exit-clause | live |
| [`ergo_joint`](#ergo-joint) | #ergo-joint | live |
| [`clausura_joint`](#clausura-joint) | #clausura-joint | live |
| [`clausura_expr`](#clausura-expr) | #clausura-expr | live |
| [`compact_clausura_expr`](#compact-clausura-expr) | #compact-clausura-expr | live |
| [`clausura_signature`](#clausura-signature) | #clausura-signature | live |
| [`fac_block`](#fac-block) | #fac-block | live |
| [`clausura_legacy_expr`](#clausura-legacy-expr) | #clausura-legacy-expr | live |
| [`clausura_params`](#clausura-params) | #clausura-params | live |
| [`clausura_param`](#clausura-param) | #clausura-param | live |
| [`genus_decl`](#genus-decl) | #genus-decl | live |
| [`genus_member`](#genus-member) | #genus-member | live |
| [`nondum_method_decl`](#nondum-method-decl) | #nondum-method-decl | live |
| [`genus_field_decl`](#genus-field-decl) | #genus-field-decl | live |
| [`genus_const_decl`](#genus-const-decl) | #genus-const-decl | live |
| [`field_decl`](#field-decl) | #field-decl | live |
| [`functio_method_decl`](#functio-method-decl) | #functio-method-decl | live |
| [`annotation`](#annotation) | #annotation | live |
| [`annotation_name`](#annotation-name) | #annotation-name | live |
| [`braced_annotation`](#braced-annotation) | #braced-annotation | live |
| [`annotation_field_list`](#annotation-field-list) | #annotation-field-list | live |
| [`annotation_field`](#annotation-field) | #annotation-field | live |
| [`annotation_sugar`](#annotation-sugar) | #annotation-sugar | live |
| [`nucleum_annotation`](#nucleum-annotation) | #nucleum-annotation | live |
| [`nucleum_sugar`](#nucleum-sugar) | #nucleum-sugar | live |
| [`nucleum_braced`](#nucleum-braced) | #nucleum-braced | live |
| [`nucleum_modifier`](#nucleum-modifier) | #nucleum-modifier | live |
| [`nucleum_tier`](#nucleum-tier) | #nucleum-tier | live |
| [`faber_annotation`](#faber-annotation) | #faber-annotation | live |
| [`faber_directive`](#faber-directive) | #faber-directive | live |
| [`faber_deprecated_directive`](#faber-deprecated-directive) | #faber-deprecated-directive | live |
| [`faber_diagnostic_directive`](#faber-diagnostic-directive) | #faber-diagnostic-directive | live |
| [`faber_diagnostic_target`](#faber-diagnostic-target) | #faber-diagnostic-target | live |
| [`radix_annotation`](#radix-annotation) | #radix-annotation | live |
| [`radix_directive`](#radix-directive) | #radix-directive | live |
| [`ad_annotation`](#ad-annotation) | #ad-annotation | live |
| [`nondum_annotation`](#nondum-annotation) | #nondum-annotation | live |
| [`implendum_decl`](#implendum-decl) | #implendum-decl | live |
| [`implendum_size_decl`](#implendum-size-decl) | #implendum-size-decl | live |
| [`implendum_method_decl`](#implendum-method-decl) | #implendum-method-decl | live |
| [`typus_decl`](#typus-decl) | #typus-decl | live |
| [`ordo_decl`](#ordo-decl) | #ordo-decl | live |
| [`enum_member`](#enum-member) | #enum-member | live |
| [`discretio_decl`](#discretio-decl) | #discretio-decl | live |
| [`union_fields`](#union-fields) | #union-fields | live |
| [`union_member`](#union-member) | #union-member | live |
| [`variant`](#variant) | #variant | live |
| [`variant_fields`](#variant-fields) | #variant-fields | live |
| [`schema_decl`](#schema-decl) | #schema-decl | live |
| [`schema_column`](#schema-column) | #schema-column | live |
| [`importa_decl`](#importa-decl) | #importa-decl | live |
| [`importa_record`](#importa-record) | #importa-record | live |
| [`import_field_list`](#import-field-list) | #import-field-list | live |
| [`import_field`](#import-field) | #import-field | live |
| [`ex_field`](#ex-field) | #ex-field | live |
| [`visibilitas_field`](#visibilitas-field) | #visibilitas-field | live |
| [`nomen_field`](#nomen-field) | #nomen-field | live |
| [`ut_field`](#ut-field) | #ut-field | live |
| [`omnia_field`](#omnia-field) | #omnia-field | live |
| [`importa_sugar`](#importa-sugar) | #importa-sugar | live |
| [`import_target`](#import-target) | #import-target | live |
| [`публичный`](#publica) | #publica | live |
| [`named_import`](#named-import) | #named-import | live |
| [`wildcard_import`](#wildcard-import) | #wildcard-import | live |
| [`selective_import`](#selective-import) | #selective-import | live |
| [`import_value_binding`](#import-value-binding) | #import-value-binding | live |
| [`type_annotation`](#type-annotation) | #type-annotation | live |
| [`concrete_type`](#concrete-type) | #concrete-type | live |
| [`union_hole_type`](#union-hole-type) | #union-hole-type | live |
| [`intersection_type`](#intersection-type) | #intersection-type | live |
| [`owned_type`](#owned-type) | #owned-type | live |
| [`base_type`](#base-type) | #base-type | live |
| [`param_int_type`](#param-int-type) | #param-int-type | live |
| [`param_float_type`](#param-float-type) | #param-float-type | live |
| [`param_decimal_type`](#param-decimal-type) | #param-decimal-type | live |
| [`param_bits_type`](#param-bits-type) | #param-bits-type | live |
| [`bounded_text_type`](#bounded-text-type) | #bounded-text-type | live |
| [`failable_promissum_type`](#failable-promissum-type) | #failable-promissum-type | live |
| [`ratio_type`](#ratio-type) | #ratio-type | live |
| [`hole_type`](#hole-type) | #hole-type | live |
| [`qualified_type`](#qualified-type) | #qualified-type | live |
| [`type_head`](#type-head) | #type-head | live |
| [`type_arguments`](#type-arguments) | #type-arguments | live |
| [`type_argument`](#type-argument) | #type-argument | live |
| [`labeled_type_argument`](#labeled-type-argument) | #labeled-type-argument | live |
| [`range_argument`](#range-argument) | #range-argument | live |
| [`sized_range_argument`](#sized-range-argument) | #sized-range-argument | live |
| [`range_glyph`](#range-glyph) | #range-glyph | live |
| [`range_bound`](#range-bound) | #range-bound | live |
| [`width_type_sugar`](#width-type-sugar) | #width-type-sugar | live |
| [`shape_suffix`](#shape-suffix) | #shape-suffix | live |
| [`figura`](#figura) | #figura | live |
| [`spelled_lift`](#spelled-lift) | #spelled-lift | live |
| [`lift_extent`](#lift-extent) | #lift-extent | live |
| [`figura_product`](#figura-product) | #figura-product | live |
| [`figura_primary`](#figura-primary) | #figura-primary | live |
| [`figura_list`](#figura-list) | #figura-list | live |
| [`function_type`](#function-type) | #function-type | live |
| [`type_list`](#type-list) | #type-list | live |
| [`si_stmt`](#si-stmt) | #si-stmt | live |
| [`si_tail`](#si-tail) | #si-tail | live |
| [`secus_clause`](#secus-clause) | #secus-clause | live |
| [`statement_body`](#statement-body) | #statement-body | live |
| [`arm`](#arm) | #arm | live |
| [`else_arm`](#else-arm) | #else-arm | live |
| [`dum_stmt`](#dum-stmt) | #dum-stmt | live |
| [`itera_stmt`](#itera-stmt) | #itera-stmt | live |
| [`itera_clause`](#itera-clause) | #itera-clause | live |
| [`implied_range`](#implied-range) | #implied-range | live |
| [`unbounded_range`](#unbounded-range) | #unbounded-range | live |
| [`itera_binding`](#itera-binding) | #itera-binding | live |
| [`apud_clause`](#apud-clause) | #apud-clause | live |
| [`elige_stmt`](#elige-stmt) | #elige-stmt | live |
| [`casu_elige_clause`](#casu-elige-clause) | #casu-elige-clause | live |
| [`ceterum_clause`](#ceterum-clause) | #ceterum-clause | live |
| [`discerne_stmt`](#discerne-stmt) | #discerne-stmt | live |
| [`discriminants`](#discriminants) | #discriminants | live |
| [`subject_path`](#subject-path) | #subject-path | live |
| [`casu_variant_clause`](#casu-variant-clause) | #casu-variant-clause | live |
| [`patterns`](#patterns) | #patterns | live |
| [`pattern`](#pattern) | #pattern | live |
| [`pattern_atom`](#pattern-atom) | #pattern-atom | live |
| [`negated_number`](#negated-number) | #negated-number | live |
| [`type_pattern`](#type-pattern) | #type-pattern | live |
| [`ut_pattern`](#ut-pattern) | #ut-pattern | live |
| [`pattern_binding`](#pattern-binding) | #pattern-binding | live |
| [`custodi_stmt`](#custodi-stmt) | #custodi-stmt | live |
| [`si_guard_clause`](#si-guard-clause) | #si-guard-clause | live |
| [`ex_stmt`](#ex-stmt) | #ex-stmt | live |
| [`extract_fields`](#extract-fields) | #extract-fields | live |
| [`extract_field`](#extract-field) | #extract-field | live |
| [`ceteri_field`](#ceteri-field) | #ceteri-field | live |
| [`redde_stmt`](#redde-stmt) | #redde-stmt | live |
| [`exspecta_stmt`](#exspecta-stmt) | #exspecta-stmt | live |
| [`await_rhs`](#await-rhs) | #await-rhs | planned |
| [`cede_stmt`](#cede-stmt) | #cede-stmt | live |
| [`rumpe_stmt`](#rumpe-stmt) | #rumpe-stmt | live |
| [`perge_stmt`](#perge-stmt) | #perge-stmt | live |
| [`tacet_stmt`](#tacet-stmt) | #tacet-stmt | live |
| [`siste_stmt`](#siste-stmt) | #siste-stmt | live |
| [`iace_stmt`](#iace-stmt) | #iace-stmt | live |
| [`iace_expr`](#iace-expr) | #iace-expr | live |
| [`iace_guarded_expr`](#iace-guarded-expr) | #iace-guarded-expr | live |
| [`cape_clause`](#cape-clause) | #cape-clause | live |
| [`adfirma_stmt`](#adfirma-stmt) | #adfirma-stmt | live |
| [`requirit_stmt`](#requirit-stmt) | #requirit-stmt | live |
| [`reice_stmt`](#reice-stmt) | #reice-stmt | live |
| [`expression`](#expression) | #expression | live |
| [`transfer`](#transfer) | #transfer | live |
| [`value_marker`](#value-marker) | #value-marker | live |
| [`assignment`](#assignment) | #assignment | live |
| [`inc_dec_stmt`](#inc-dec-stmt) | #inc-dec-stmt | live |
| [`place`](#place) | #place | live |
| [`ternary`](#ternary) | #ternary | live |
| [`aut_expr`](#aut-expr) | #aut-expr | live |
| [`et_expr`](#et-expr) | #et-expr | live |
| [`equality`](#equality) | #equality | live |
| [`equality_tail`](#equality-tail) | #equality-tail | live |
| [`comparison`](#comparison) | #comparison | live |
| [`format_expr`](#format-expr) | #format-expr | live |
| [`bitwise_or_expr`](#bitwise-or-expr) | #bitwise-or-expr | live |
| [`bitwise_xor_expr`](#bitwise-xor-expr) | #bitwise-xor-expr | live |
| [`bitwise_and_expr`](#bitwise-and-expr) | #bitwise-and-expr | live |
| [`shift_expr`](#shift-expr) | #shift-expr | live |
| [`range_expr`](#range-expr) | #range-expr | live |
| [`range_tail`](#range-tail) | #range-tail | live |
| [`additive_expr`](#additive-expr) | #additive-expr | live |
| [`multiplicative_expr`](#multiplicative-expr) | #multiplicative-expr | live |
| [`vel_expr`](#vel-expr) | #vel-expr | live |
| [`vel_rhs`](#vel-rhs) | #vel-rhs | live |
| [`vel_range_tail`](#vel-range-tail) | #vel-range-tail | live |
| [`unary_expr`](#unary-expr) | #unary-expr | live |
| [`rounding_expr`](#rounding-expr) | #rounding-expr | live |
| [`gradient_expr`](#gradient-expr) | #gradient-expr | live |
| [`gradient_selection`](#gradient-selection) | #gradient-selection | live |
| [`gradient_place`](#gradient-place) | #gradient-place | live |
| [`cast_expr`](#cast-expr) | #cast-expr | live |
| [`conversio_expr`](#conversio-expr) | #conversio-expr | live |
| [`conversio_tail`](#conversio-tail) | #conversio-tail | live |
| [`via_clause`](#via-clause) | #via-clause | live |
| [`inline_default`](#inline-default) | #inline-default | live |
| [`call_expr`](#call-expr) | #call-expr | live |
| [`call_suffix`](#call-suffix) | #call-suffix | live |
| [`member_suffix`](#member-suffix) | #member-suffix | live |
| [`transpose_suffix`](#transpose-suffix) | #transpose-suffix | live |
| [`imaginary_suffix`](#imaginary-suffix) | #imaginary-suffix | live |
| [`optional_suffix`](#optional-suffix) | #optional-suffix | live |
| [`non_null_suffix`](#non-null-suffix) | #non-null-suffix | live |
| [`argument_list`](#argument-list) | #argument-list | live |
| [`argument`](#argument) | #argument | live |
| [`call_marker`](#call-marker) | #call-marker | live |
| [`template_argument`](#template-argument) | #template-argument | live |
| [`literal`](#literal) | #literal | live |
| [`regex_literal`](#regex-literal) | #regex-literal | live |
| [`primary`](#primary) | #primary | live |
| [`ad_expr`](#ad-expr) | #ad-expr | live |
| [`ad_opener`](#ad-opener) | #ad-opener | live |
| [`array_literal`](#array-literal) | #array-literal | live |
| [`array_element_list`](#array-element-list) | #array-element-list | live |
| [`array_element`](#array-element) | #array-element | live |
| [`iuncta_expr`](#iuncta-expr) | #iuncta-expr | live |
| [`json_literal`](#json-literal) | #json-literal | live |
| [`json_member`](#json-member) | #json-member | live |
| [`typed_constructor`](#typed-constructor) | #typed-constructor | live |
| [`field_list`](#field-list) | #field-list | live |
| [`field_init`](#field-init) | #field-init | live |
| [`field_key`](#field-key) | #field-key | live |
| [`construction_source`](#construction-source) | #construction-source | live |
| [`json_value`](#json-value) | #json-value | live |
| [`json_object`](#json-object) | #json-object | live |
| [`json_array`](#json-array) | #json-array | live |
| [`json_string`](#json-string) | #json-string | live |
| [`json_number`](#json-number) | #json-number | live |
| [`finge_expr`](#finge-expr) | #finge-expr | live |
| [`qualified_ident`](#qualified-ident) | #qualified-ident | live |
| [`praefixum_expr`](#praefixum-expr) | #praefixum-expr | live |
| [`scriptum_expr`](#scriptum-expr) | #scriptum-expr | live |
| [`lege_expr`](#lege-expr) | #lege-expr | live |
| [`mapa_expr`](#mapa-expr) | #mapa-expr | live |
| [`reducta_head`](#reducta-head) | #reducta-head | live |
| [`reducta_expr`](#reducta-expr) | #reducta-expr | live |
| [`reducta_op`](#reducta-op) | #reducta-op | live |
| [`reducta_source`](#reducta-source) | #reducta-source | live |
| [`implied_range_tight`](#implied-range-tight) | #implied-range-tight | live |
| [`reducta_group`](#reducta-group) | #reducta-group | live |
| [`group_key`](#group-key) | #group-key | live |
| [`reducta_body`](#reducta-body) | #reducta-body | live |
| [`carried_reducta_expr`](#carried-reducta-expr) | #carried-reducta-expr | live |
| [`scan_expr`](#scan-expr) | #scan-expr | live |
| [`scan_op`](#scan-op) | #scan-op | live |
| [`scan_group`](#scan-group) | #scan-group | live |
| [`scan_order_clause`](#scan-order-clause) | #scan-order-clause | live |
| [`sort_expr`](#sort-expr) | #sort-expr | live |
| [`sort_direction`](#sort-direction) | #sort-direction | live |
| [`sort_body`](#sort-body) | #sort-body | live |
| [`filum_clause`](#filum-clause) | #filum-clause | live |
| [`capta_expr`](#capta-expr) | #capta-expr | live |
| [`object_pattern`](#object-pattern) | #object-pattern | live |
| [`pattern_property`](#pattern-property) | #pattern-property | live |
| [`array_pattern`](#array-pattern) | #array-pattern | live |
| [`array_pattern_element`](#array-pattern-element) | #array-pattern-element | live |
| [`nota_stmt`](#nota-stmt) | #nota-stmt | live |
| [`entry_header`](#entry-header) | #entry-header | live |
| [`incipit_stmt`](#incipit-stmt) | #incipit-stmt | live |
| [`probandum_decl`](#probandum-decl) | #probandum-decl | live |
| [`probandum_body`](#probandum-body) | #probandum-body | live |
| [`proba_stmt`](#proba-stmt) | #proba-stmt | live |
| [`proba_modifier`](#proba-modifier) | #proba-modifier | live |
| [`praepara_block`](#praepara-block) | #praepara-block | live |
| [`fac_stmt`](#fac-stmt) | #fac-stmt | live |
| [`fac_modifier`](#fac-modifier) | #fac-modifier | live |
| [`sexp_ir_section`](#sexp-ir-section) | #sexp-ir-section | live |
| [`latex_explain_section`](#latex-explain-section) | #latex-explain-section | live |
| [`lean_section`](#lean-section) | #lean-section | live |

## Lexicon Appendix {#lexicon}

The lexical tier is descriptive and remains owned by the live lexer and
driver. `capture-pending` rows intentionally carry no invented token shape.

| Terminal | Status | Capture notes |
|---|---|---|
| `IDENTIFIER` | `capture-pending` | Lexical tier. Empty RHS; status is capture-pending. radix-lexer / driver / parser is the authority (crates/radix-lexer/src/). Not a second lexer spec. scan.rs scan_identifier; Unicode XID_Start or '_' then XID_Continue or '_'; NFKC intern; TokenKind::Ident (keywords also lex as identifiers) |
| `MATH_WORD` | `capture-pending` | not a distinct lexer token; an IDENTIFIER whose reader spelling is the code locale's method name for one of the seventeen keys in radix_lexer::MATH_PREFIX_KEYS (the standard math names sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh, plus sigmoid, rsqrt, exp, ln and abs, untranslated across packs); parser math_prefix_word claims it only in the unary_expr slot, before a same-line token that can only start an operand (a non-keyword identifier, a number, '(', a radical, a rounding opener), separated by whitespace except before '(' (`иначе_если(x)` ≡ `иначе_если (x)` ≡ `иначе_если x`); never reserved; when a binding with the same spelling is in scope, the prefix form (`cos x`, `cos(x)`) is refused with `E0504`; operand uses (`exp - 127`) mean the binding; declaring the binding warns with `W0036`; reach the built-in with the method form (`x.cos()`), while qualified (`m.cos`) and method uses are not bare |
| `NUMBER` | `capture-pending` | scan.rs scan_number; decimal/hex/bin/oct integers and floats with '_' separators; TokenKind::Integer(u64) when it fits u64, TokenKind::BigInteger(text) when longer (no upper bound; inf track, F9 ruling 34), or FloatText; a BigInteger is legal only in an expression literal or `случай` constant pattern (its value must fit the receiving slot: always an `inf` slot, otherwise the slot's range) and is a parse error in a NATURAL, enum-member or JSON-literal position (a JSON integer keeps the signed 64-bit wire range: `json_integer_overflow` / `json_integer_underflow`); '∞' lexes as TokenKind::Infinity, never an `inf` value |
| `NATURAL` | `capture-pending` | not a distinct lexer token; TokenKind::Integer (so at most u64::MAX; a BigInteger here is a parse error) used as magnitudo capacity in type position, as the count of a `тест` modifier (`таймаут`, `повтори`, `хрупкий`; a float is `test_modifier_integer`), and as a function's `выход` code (no fraction/exponent) |
| `STRING` | `capture-pending` | scan.rs scan_string / scan_guillemet_block_string; double-quoted or guillemet block; TokenKind::String |
| `ASCII_STRING` | `capture-pending` | scan.rs scan_ascii_string; single-quoted; TokenKind::AsciiString |
| `BACKTICK_STRING` | `capture-pending` | scan.rs scan_backtick_string; backtick forma template; TokenKind::BacktickString |
| `OCTETI_STRING` | `capture-pending` | scan.rs scan_octeti_string; pipe-delimited hex; TokenKind::OctetiString |
| `REGEX_TYPE_WORD` | `capture-pending` | the file locale's regex type word (English `regex`); the lexer opens a raw body at `/` only after this spelling or `_`; not a lexer token |
| `REGEX_BODY` | `capture-pending` | scan.rs scan_slash; raw body between slashes, only after the regex type word or `_`; TokenKind::RegexString |
| `NEWLINE` | `capture-pending` | scan.rs scan_line_break; LF or CRLF; TokenKind::Newline |
| `WIDTH_MARKER` | `capture-pending` | parser type-position identifier i8/i16/i32/i64/i128/i256/i512 or u8/u16/u32/u64/u128/u256/u512 (other widths use signed[W] or unsigned[W]; non-native sub-64 widths are bit-packed in tensors and sit in the next native register as scalars; wide widths above 64 lower via native 128-bit registers or fixed-count [u64; ceil(W / 64)] limbs) and decimal d64 (numerus and exactus), f16/bf16/f32/f64 (fractus only); every integer width (modulus; no d64, no float); every integer width and float width f16..f64 (saturatus; no d64); integer widths, d64 and float widths (exactus; a float cell traps only when a non-finite value is stored or converted into it); the unbounded integer marker `inf` (numerus, exactus, modulus and saturatus all name the same type; locale-invariant, not a keyword; never prefixed sugar; not a float width; not a tensor, sparsa, vector or matrix element; host-only, so no kernel or AIR-lane position takes it); not a lexer token |
| `COMPLEX_WIDTH_SUGAR` | `capture-pending` | parser type-position identifier cf32 or cf64 (locale-invariant, type-position and braced-constructor head only so value identifiers stay unreserved); long form complexus<f32> / complexus<f64> (en complex<f32> / complex<f64>); not a lexer token |
| `LISTA_WIDTH_SUGAR` | `capture-pending` | parser type-position l + numeric WIDTH_MARKER (except inf) or b8/b16/b32/b64/b128/b256/b512: lb8..lb512 denote lista<b8>..lista<b512>; other collection prefixes do not accept bits widths; not a lexer token |
| `TENSOR_WIDTH_SUGAR` | `capture-pending` | parser type-position t + WIDTH_MARKER; not a lexer token |
| `SPARSA_WIDTH_SUGAR` | `capture-pending` | parser type-position s + WIDTH_MARKER; not a lexer token |
| `VECTOR_WIDTH_SUGAR` | `capture-pending` | parser type-position v + WIDTH_MARKER; not a lexer token |
| `MATRIX_WIDTH_SUGAR` | `capture-pending` | parser type-position m + WIDTH_MARKER; not a lexer token |
| `FRONTMATTER_DELIMITER` | `capture-pending` | driver peels a whole line that is exactly +++ before lexing (the legacy header pair) |
| `TOML_LINES` | `capture-pending` | driver; TOML body between FRONTMATTER_DELIMITER lines, or of a +++ toml section |
| `TOML_MARKER` | `capture-pending` | driver peels a whole line that is exactly `+++ toml`, on line 1 only, before lexing |
| `FABER_MARKER` | `capture-pending` | driver peels a whole line that is exactly `+++ фабер` before lexing |
| `FABER_TEST_MARKER` | `capture-pending` | driver peels a whole line that is exactly `+++ фабер test` before lexing; `test` is reserved on faber sections beside the reserved stream names stdin/stdout/stderr. The test section is compiled and run only by `фабер test`; a file whose only Faber section is the tests is a test-only file (its first marker line declares what the file is), which nothing imports and `фабер run`/`фабер build` refuse or skip |
| `STREAM_MARKER` | `capture-pending` | driver peels a whole line `+++ <text|json|jsonl|base64> <stdin|stdout|stderr>` before lexing; a base64 stream ends with ` sha256:<64 lowercase hex>`, the digest of its decoded bytes; other recognized markers include the S-expression IR markers below |
| `STREAM_LINES` | `capture-pending` | driver; raw lines of a stream section, up to the next marker line or end of file |
| `LATEX_EXPLAIN_MARKER` | `capture-pending` | Whole line `+++ latex explain`; verbatim LaTeX documentation read by `фабер explain` and `фабер explain --path`, ignored by compilation, testing, and runtime execution. |
| `LATEX_EXPLAIN_LINES` | `capture-pending` | Raw LaTeX documentation lines up to the next marker line or end of file. |
| `SEXP_HIR_MARKER` | `capture-pending` | Whole line `+++ sexp hir`; optional ` sha256:` plus exactly 64 lowercase hex digits. |
| `SEXP_MIR_MARKER` | `capture-pending` | Whole line `+++ sexp mir`; optional ` sha256:` plus exactly 64 lowercase hex digits. |
| `SEXP_KIR_MARKER` | `capture-pending` | Whole line `+++ sexp kir`; optional ` sha256:` plus exactly 64 lowercase hex digits. |
| `SEXP_IR_LINES` | `capture-pending` | Raw S-expression IR payload up to the next marker or EOF; must contain non-whitespace text. |
| `LEAN_MODEL_MARKER` | `capture-pending` | Whole line `+++ lean model`; optional ` sha256:` plus exactly 64 lowercase hex digits. |
| `LEAN_PROOF_MARKER` | `capture-pending` | Whole line `+++ lean proof`. |
| `LEAN_LINES` | `capture-pending` | Raw Lean 4 payload up to the next marker or EOF; must contain non-whitespace text. |
| `ANNOTATION_NAME` | `capture-pending` | parser; identifier spelling after @, including keyword spellings |
| `ANNOTATION_FIELD_NAME` | `capture-pending` | parser; identifier spelling in annotation field position |
| `NON_NEWLINE_TOKEN` | `capture-pending` | parser; one ordinary token other than TokenKind::Newline |
| `NO_NEWLINE` | `capture-pending` | parser zero-width constraint: adjacent parts stay on the same logical line |

## Keyword Reference {#keyword-reference}

This table is derived from the quoted Latin literals in the source
productions. It is not a second keyword authority.

| Category | Faber | Meaning |
|---|---|---|
| Iteration | `диапазон` | range iteration |
| Endpoints | `вызов` | capability call |
| Error | `утверди` | assert |
| Iteration | `исключая` | zero-start exclusive (en `exclusive`) |
| Grammar | `при` | keyword literal derived from the production |
| Expression | `аргмакс` | argmax reduction operator (en `argmax`) |
| Expression | `аргмин` | argmin reduction operator (en `argmin`) |
| Params | `аргументы` | CLI arguments modifier |
| Expression | `возрастание` | ascending sort direction (en `asc`; contextual) |
| Boolean | `или` | or |
| Params | `ось` | axis marker word: a parameter declares it (`ось int a`), a call echoes it (`t.mean(ось 1)`); shared source spelling; contextual |
| Annotation | `backward` | `@ радикс` gradient-companion directive |
| Declarations | `биты` | raw-bits generic type parameter marker (contextual) |
| Error | `поймай` | local handler |
| Error | `перехвати` | capture boundary (error channel reified as a value) |
| Params | `захват` | capturing closure/function-type modifier (en `capture`); closures and function types are capture-free by default |
| Control | `случай` | case |
| Async | `уступи` | yield |
| Params | `остаток` | rest |
| Control | `прочее` | default case |
| Objects | `лямбда` | legacy closure |
| Declarations | `столбец` | relational column (experimental; census-types) |
| Annotation | `contract` | `@ радикс` contract-role mark |
| Type | `копия` | copy ownership |
| Expression | `с` | lockstep pairing and multi-subject match separator (en `with`; contextual) |
| Control | `огради` | guard |
| Type | `ссылка` | borrow / for-in keys |
| Types | `десятичное` | decimal-constrained generic type parameter marker |
| Expression | `убывание` | descending sort direction (en `desc`; contextual) |
| Control | `сопоставь` | pattern match |
| Declarations | `объединение` | tagged union |
| Control | `до` | `for`-head stop guard (en `until`); contextual |
| Control | `пока` | `for`-head continuation guard (en `while`), standalone while / postfix while |
| Objects | `сам` | self |
| Control | `выбери` | switch |
| Control | `тогда` | compact statement-body joint |
| Params | `ошибки` | error channel |
| Testing | `откажет` | expect failure |
| Boolean | `и` | and |
| Iteration | `из` | for-of / import from / reduction source |
| Params | `выход` | exit code |
| Async | `жди` | await-discard / await-return particle |
| Annotation | `фабер` | language-owned compiler annotation root `@ фабер` |
| Control | `делай` | do block / post-test loop |
| Expression | `произведение` | product reduction operator (en `product`) |
| JSON | `false` | JSON false |
| Boolean | `ложь` | false |
| Expression | `перенос` | carried-reduction initializer introducer (en `carry`; contextual) |
| Async | `асинхронный` | async finite posture |
| Grammar | `поток` | keyword literal derived from the production |
| Objects | `вариант` | construct variant |
| Async | `генератор` | sync stream posture |
| Declarations | `константа` | immutable binding |
| Types | `вещественное` | float-constrained generic type parameter marker |
| Testing | `хрупкий` | flaky |
| Kernel | `фрагмент` | retired kernel-mode spelling; retained for migration diagnostics |
| Declarations | `функция` | function |
| Testing | `предстоит` | future |
| Params | `статический` | allocation-free callable modifier (en `static`); prefix declaration/member use remains retired |
| Declarations | `класс` | class |
| Control | `пакетно` | `делай` deferred-fault modifier (en `batch`); contextual |
| Error | `брось` | throw |
| Error | `бросает` | throws marker |
| Control | `пригодный` | device-eligibility modifier after `делай` (en `eligible`); contextual |
| Params | `неизменяемый` | explicit readonly callable modifier; receiver and parameters are protected from mutation, local mutable bindings remain permitted |
| Declarations | `интерфейс` | interface contract |
| Genus | `реализует` | implements |
| Declarations | `импорт` | import |
| Type | `изменяемый` | ownership in |
| Declarations | `начало` | entrypoint |
| Comptime | `встрой` | build-time file embed |
| Declarations | `беззнаковый` | unsigned-integer generic type parameter marker (contextual) |
| Kernel | `небезопасный` | kernel tier after the signature (en `unsafe`); contextual |
| Control | `для` | for |
| Objects | `кортеж` | tuple type/constructor |
| Kernel | `ослабленный` | kernel tier after the signature (en `relaxed`); contextual |
| Builtin | `читай` | read |
| Builtin | `строка` | line |
| Control | `устройство` | device region modifier after `делай` (en `device`); contextual |
| Declarations | `размер` | size/index generic parameter |
| Expression | `отображение` | field map expression head (en `map`; contextual; single-source subset live) |
| Expression | `макс` | maximum reduction operator (en `max`) |
| Testing | `замер` | benchmark |
| Expression | `мин` | minimum reduction operator (en `min`) |
| Type | `циклический` | modular-word policy type head (en `wrapping`) |
| Diagnostics | `предупреди` | warn |
| Error | `паника` | panic |
| Annotation | `запрети` | scoped diagnostic deny directive `@ фабер запрети(...)` (en `deny`) |
| Declarations | `имя` | import binding name |
| Annotation | `нестабильный` | availability marker `@ нестабильный` (en `@ unstable`) |
| Diagnostics | `печатай` | note |
| Kernel | `ядро` | kernel declaration head; legacy annotation also accepted |
| JSON | `null` | JSON null |
| Literals | `нуль` | null |
| Expression | `счет` | count reduction operator (en `count`) |
| Annotation | `устарело` | declaration deprecation directive `@ фабер устарело` (en `deprecated`) |
| Testing | `пропусти` | skip |
| Control | `все` | legacy `делай` deferred-fault modifier (en `all`); contextual |
| Params | `параметры` | options modifier |
| Grammar | `ordered` | keyword literal derived from the production |
| Expression | `сортировка` | sort expression head (en `sort`; contextual) |
| Declarations | `перечисление` | enum |
| Type | `владение` | owned |
| Declarations | `страница` | page-aligned buffer generic type parameter marker (contextual) |
| Iteration | `шаг` | range step |
| Control | `продолжи` | continue |
| Annotation | `разреши` | scoped diagnostic allow directive `@ фабер разреши(...)` (en `allow`) |
| Testing | `очистка` | teardown |
| Testing | `очистит` | async teardown |
| Objects | `предвычисление` | prefix expression |
| Testing | `подготовка` | setup |
| Testing | `подготовит` | async setup |
| Expression | `первый` | first-match reduction operator (en `first`; contextual) |
| Expression | `на` | grouped reduction clause (en `per`; contextual) |
| Testing | `тест` | test |
| Testing | `опиши` | test suite |
| Declarations | `публичный` | public visibility |
| Params | `чистый` | effect-free callable modifier (en `pure`) |
| Expression | `любой` | any reduction operator (en `any`; contextual) |
| Annotation | `радикс` | deprecated compiler annotation alias (retired in `hyginus`) |
| Objects | `запись` | named-field aggregate type/constructor |
| Control | `верни` | return |
| Expression | `свертка` | reduction expression head (en `reduce`; contextual) |
| Declarations | `модуль` | file module name (contextual) |
| Error | `отклони` | reject |
| Testing | `повтори` | repeat |
| Error | `требуй` | require |
| Endpoints | `ответ` | handler-annotation end of the same call (own identity, en `answer`) |
| Control | `прерви` | break |
| Expression | `скан` | ordered prefix-scan head (shared source spelling; contextual) |
| Expression | `исключая` | exclusive prefix-scan mode (shared source spelling; contextual) |
| Expression | `включая` | inclusive prefix-scan mode (shared source spelling; contextual) |
| Expression | `порядок` | scan order-clause introducer (shared source spelling; contextual) |
| Expression | `итог` | prefix-scan total-mode introducer (shared source spelling; contextual) |
| Declarations | `схема` | relational heading (experimental; census-types) |
| Diagnostics | `пиши` | diagnostic channel |
| Builtin | `формат` | write |
| Control | `иначе` | else |
| Control | `если` | if |
| Declarations | `знаковый` | signed-integer generic type parameter marker (contextual) |
| Control | `иначе_если` | else-if |
| Boolean | `каждый` | element-wise `либо`/`⁇` modifier: fill each nihil cell (en `each`; contextual) |
| Statement | `стоп` | carried-reduction stop statement (en `stop`; contextual) |
| Declarations | `пусть` | write-once local |
| Testing | `только` | only |
| Testing | `исключительно` | only-in |
| Params | `раскрой` | spread |
| Declarations | `опциональный` | optional declaration slot |
| Expression | `сумма` | sum reduction operator (en `sum`) |
| Control | `бездействие` | no-op |
| Testing | `метка` | tag |
| Testing | `таймаут` | timeout |
| JSON | `true` | JSON true |
| Declarations | `тип` | type alias |
| Control | `когда` | contextual value conditional (en `when`) |
| Iteration | `включая` | zero-start inclusive (en `inclusive`) |
| Params | `как` | as / alias |
| Declarations | `изменяемый` | mutable binding |
| Boolean | `либо` | nullable default (the universal `⁇` glyph shares the expression tier) |
| Declarations | `слово` | word-aligned generic type parameter marker (contextual) |
| Boolean | `истина` | true |
| Conversion | `через` | convert-hint clause, reduction operator clause, scan operator clause or sort direction clause (contextual) |
| Diagnostics | `отладь` | debug |
| Declarations | `видимость` | visibility field |

## Comma Separator Table {#comma-separator-law}

Optional commas are forbidden. The source currently has no `','?`
positions; every comma-bearing production is either required or absent.

| Production | Source row |
|---|---|
| — | no optional comma positions |

## Normative Language Notes {#normative-language-notes}

Formal grammar for the Faber programming language. This file is the canonical
grammar and spec-commentary surface for the public language; the compiler
(Radix) implements it. The rendered, localized grammar is published on
[the documentation site](https://faberlang.dev/en-US/reference/grammar.html).

Documentation contract: runnable language reference programs live in the
language corpus, [`corpus/`](../corpus/), with an optional `+++` header
(`term`, `syntax`, `related`, …). `фабер explain` loads the exempla reference
pack from disk. Prefer the language corpus + EBNF for new reference work.

---

## Program Structure

Faber source files are raw text peeled by the driver before lexing. File
sections and their TOML header are not part of the token grammar. Within Faber syntax, spaces,
tabs, and newlines are trivia unless a production explicitly names `NEWLINE`.
Canonical forms are safe to compress onto one line. Any line-sensitive syntax is
explicitly sugar; a compressor must expand it when a lossless canonical mapping
exists, and otherwise preserve its boundary or reject compression. Line comments
remain line-oriented trivia and must be removed or relocated safely by a compressor.


Uppercase names are lexical terminals. `FRONTMATTER_DELIMITER` is a whole line
that is exactly `+++`; `TOML_LINES` is the possibly empty sequence of complete
TOML lines before the next marker line. `TOML_MARKER`, `LATEX_EXPLAIN_MARKER`, `FABER_MARKER` and
`STREAM_MARKER` are the whole lines `+++ toml`, `+++ latex explain`, `+++ фабер` and
`+++ <format> <stream> [sha256:<hex>]`; `LATEX_EXPLAIN_LINES` is the verbatim LaTeX payload
of an explain section, and `STREAM_LINES` is the raw text of a stream section.
`NON_NEWLINE_TOKEN` means one
ordinary source token other than a newline. `ANNOTATION_NAME` and
`ANNOTATION_FIELD_NAME` are identifier spellings in annotation-owned contexts;
they include spellings that are keywords in other contexts. `NO_NEWLINE` is a
zero-width constraint requiring adjacent grammar parts to remain on the same
logical line.

### File sections (`+++`)

A source file may label parts of itself with section markers. A marker is a
whole line `+++ <format> [<name>] [hash]`, with single spaces between the words.
The markers are:

| Marker | Section |
| --- | --- |
| `+++ toml` | the TOML header; only on line 1 |
| `+++ latex explain` | LaTeX documentation section for `фабер explain` (verbatim, ignored by compilation) |
| `+++ фабер` | the program |
| `+++ <format> stdin` | input fed to the program by test tooling |
| `+++ <format> stdout` | expected standard output |
| `+++ <format> stderr` | expected standard error |
| `+++ lean model [sha256:<hex>]` | generated Lean 4 model section, optionally freshness-stamped (ignored by compilation) |
| `+++ lean proof` | authored Lean 4 proof section, preserved verbatim by `фабер format` (ignored by compilation) |

A stream section's format says how its payload is written and compared:

| Format | Payload | Compared |
| --- | --- | --- |
| `text` | text | under the whitespace rule below |
| `json` | one JSON document | by value: key order and whitespace ignored, arrays in order, numbers by exact decimal value |
| `jsonl` | one JSON document per line | line by line by value; blank lines ignored |
| `base64` | standard Base64, hard-wrapped like email (76 characters) | as exact bytes |

A `base64` marker ends with the SHA-256 digest of the decoded bytes,
`+++ base64 stdout sha256:<64 lowercase hex>`. The compiler checks it; the
error for a missing or wrong digest prints the right one, and the formatter
never recomputes it. A `base64` section over 64 KiB decoded, or with lines wider
than 76 characters, draws a warning: embedded payloads are for test cases, not
an embedded file system. `base64` is how a test checks exact bytes, such as
trailing spaces or a missing final newline, which the text rule ignores.

Every marker opens a section. There are no closers: a section runs to the next
marker line or the end of the file. Each section, and each stream whatever its
format, appears at most once, in any order; the parser accepts any order, except
that the header is always on line 1. One empty line immediately before each
marker after the first line is a separator, not section content. Any additional
empty lines before a marker belong to the section above it. The reader removes
exactly the one separator line and preserves the others. Any other line that
starts with `+++` is an error; it is never lexed. A marker-shaped line inside a
multi-line string still splits the file, so build such a line with a template
hole or a helper.

`фабер format` writes the header first, then `+++ latex explain`, then the program, then tests, then run
fixtures ordered by stream: stdin, stdout, stderr, then S-expression IR sections (`hir`, `mir`, `kir`), then Lean sections (`+++ lean model`, `+++ lean proof`) (keeping an implicit code-first program before trailing sections). Fixture format does not affect
its position, and repeated sections of the same kind keep their order. The
formatter preserves section payload bytes while sorting and normalizing
separators; an unknown kind stays among the same neighbours and is reported.

Where the program is:

- **No markers at all:** the whole file is the program. Most files never use a
  marker.
- **A file that starts with code:** everything before the first marker is the
  program, and sections may follow it.
- **Once a marker has appeared,** the program needs its own `+++ фабер` line.
  `+++ фабер` is also allowed on line 1, as an explicit start of the program.
- Markers with no program, and an empty program section, are errors.

The legacy header is permanent. A bare `+++` on line 1 opens a TOML header, and
the next bare `+++` ends it and starts the program: exactly `+++ toml` …
`+++ фабер`. Sections may follow the program. A bare `+++` anywhere else is an
error; in particular `+++ toml` is closed by `+++ фабер`, never by a bare
`+++`. The formatter keeps whichever header form it finds.

`check`, `run`, `build` and `emit` compile only the program section and ignore
the others; programs cannot read any section. Diagnostics point at lines of the
original file. `format` rewrites the program section and writes recognized
sections in the canonical order above, keeping their payload bytes unchanged. Structural
errors are `PARSE052`, with one issue per error (`malformed_section_marker`,
`unknown_section_format`, `unknown_section_name`, `duplicate_section`,
`toml_not_first_line`, `stray_bare_marker`, `marker_inside_legacy_header`,
`toml_closed_by_bare_marker`, `missing_faber_section`, `empty_faber_section`,
`unterminated_legacy_header`, `byte_order_mark`, `base64_hash_missing`,
`base64_hash_mismatch`, `invalid_base64`); `base64_section_over_cap` and
`base64_line_too_long` are `PARSE052` warnings.

The header is parsed as a generic TOML document in the compiler driver — not
parsed as Faber statements. Authors may attach arbitrary metadata keys; tooling
reads known keys such as `locale`, `edition`, `фабер`, `group`, `sectio`, and `[probanda]` via accessors.
The optional `фабер` key declares a compiler version requirement using Faber
range syntax: an exact version (`"1.34.0"`), an open-ended minimum
(`"1.34.0 ‥ ∞"` or `"1.34.0 … ∞"`), a half-open range (`"1.34.0 ‥ 2.0.0"`),
or a closed inclusive range (`"1.34.0 … 1.38.0"`). Malformed constraints report
`E1891` and unsatisfied compiler versions report `E1892` before lexing.
`фабер` package tooling consumes those package keys. Package authority for
`[package]`, `[paths]`, and `[build]` remains `фабер.toml`; conflicting
header values are rejected in package mode.

`фабер corpus` feeds a stdin section to the program, then closes stdin, and
compares stdout and stderr sections with the program's output by their format.
Output that is not valid JSON against a `json` or `jsonl` section is its own
failure. For `text`, both sides of a comparison are normalized the same way:
line endings read as LF;
trailing spaces and tabs at the end of a line, blank lines at the start or end
of the section, and the final newline are ignored. Indentation, spacing inside a
line, blank lines in the middle of a section and every other character are
compared exactly. A `text`, `json` or `jsonl` stdin is fed in that normalized
form, with a final newline; a `base64` stdin is fed byte for byte.
Expectations come only from a file's sections; a stream with no section is not
checked.

Example, in spec order: input, expected output, then the program.

```fab
+++ toml
locale = "en"

+++ text stdin
10
32

+++ text stdout
total 42

+++ faber
main {
    mut int total ← 0
    while true {
        let string ∪ none next ← line
        if next ≡ null {
            break
        }
        total ← total + ((next coalesce "") ↦ int)
    }
    print "total §"(total)
}
```

The legacy form, code first:

```fab
+++
group = "exempla.directiva"
sectio = "smoke"
+++

incipit {}

+++ text stdout
```

Line-start `§` file directives were removed. Put file metadata in the `+++`
header instead. Inside quoted strings, `§` remains the string-template hole
(see **Call and Member Access** below).

### Comma separator law

Every comma position is either required or forbidden. Optional commas do not
exist.

**Item lists** — homogeneous entries inside a bounded header (`lista` literals,
call arguments, parameters, type argument lists, figura lists, field-init
lists, `перечисление` members, `объединение` variant lists, JSON members and array
elements, annotation / import / nucleum fields, output statement lists) —
require a comma between adjacent items and forbid one after the last.

**Output words** may be bound (with a warning). If bound, `print(x)` calls
the binding and `print x` is refused.
FABER-2-SUNSET: `print`, `write`, `warn`, `debug`, `read line` are deprecated
legacy forms.
Use `import from "norma:console"`: `console.out ⇇ "§\n"(x)` (`console.err` for
`warn`/`debug`; omit `\n` for `write`), `console.read_line()` for line input.
Bare `read` reads all input. MIR joins with single spaces if all types
support grouped display or the first of two or three is a string literal
(data, not a template). Otherwise it writes each separately.

**Declaration blocks** — self-annotating declarations (statements, `класс`
members, `интерфейс` methods, `объединение` payload fields) — contain no commas.
Entries are trivia-delimited.

---

## Declarations

Declarations are top-level. A `функция` and the type declarations (`класс`,
`интерфейс`, `тип`, `перечисление`, `объединение`, `схема`) may not appear inside a
block; the parser rejects them there (`declaration_not_top_level`). Methods
live in `класс` bodies. For a local function, bind a closure; for recursion,
use a top-level function.

### Type and name holes

`_` fills a **type-level slot**; `?` fills a **name slot** (operator ruling
2026-11-02). Neither is a substitute for the other. `_` remains the type hole
in `let _ x ← e`, `_ { … }`, `tf32[_]`, and `_ /regex/`; in a
`case _` pattern it remains the match-anything wildcard. `?` is accepted in every positional name slot: a `let` binding, a function or
closure parameter, an array-pattern element, a variant-payload binder, or a loop binder. A name hole binds nothing, cannot be read, may
repeat in one scope, and raises no unused-binding warning. The explicit
mutability/access/constant forms do not turn `?` into a name: `mut ?`, `ref ?`,
and `const ?` are refused by name. Any written loop or carried-reduction binder
opens with `let` or `mut` (`пусть` or `изменяемый`); the entire binder series may be
omitted when no values are bound. The old `let _` loop binder, the lone
`let int _ ← e` binding and the `_` array-pattern element are retired: omit a
discarded loop binder (or write `let ?`), write `let int ? ← e`, and write
`[?, medius, ?]` for discarded array elements.

### Values and acquisitions

Types have three relevant categories: scalars copy as values; bounded buffers are
explicit inline values that deep-copy and never share; unbounded reference
containers (such as `lista<T>`, maps and sets) may share. Bounded buffers include
fixed and ranged `lista<T, [N]>` / `lista<T, [lo ‥ hi]>`,
`textus[N]`, `ascii[N]`, and bounded queues and stacks.

An acquisition of a bounded buffer from a named place into a binding, field store, construction
field or container-read binding, or a field return, requires an explicit choice.
Returning a borrowed parameter itself likewise requires an explicit acquisition;
owned or copied parameters can be returned as local values. The choices are:
An explicit copy (la `exemplum`, en `copy`) makes an independent deep copy;
an explicit move (la `penes`, en `own`) makes the source dead; or
`ссылка` binds a read-only borrowed view. There is no writable alias in
bindings. Fresh literals, call results and explicit copy expressions need no marker;
function arguments follow their parameter modes (unmarked and `ссылка` borrow
read-only, `изменяемый` is exclusive in-out, and move and copy modes echo at the call).
Returning a local at its last use is a move and needs no marker.

A closure cannot capture a bounded buffer from a named place at all: pass it
as a closure parameter instead. Acquisition markers do not repair a capture;
closures otherwise share enclosing scope by reference.
Array elements and spread operands accept `копия` before the element or `раскрой`
(en `spread`); a marker on the whole literal does not mark its operands. Other
argument markers (`ссылка`, `изменяемый`, `владение`) at elements remain unparsed. The
explicit-value acquisition rule does not change `paginae`, loop or match binders.

### Variables


- `пусть` (en `let`) = run-time name, write-once: `пусть T name ← e` states the
  type, `пусть _ name ← e` infers it. Every declaration writes its type slot;
  `_` is the explicit request to infer, and the type-omitted `пусть name ← e`
  (likewise `изменяемый name`, `ссылка name`, `константа name`) is `PARSE010`
  `binding_type_slot_required`. It may be declared without an initializer and
  assigned exactly once later, then frozen, except a size witness, which needs
  its initializer immediately. `изменяемый` (en `mut`) = writable name
  (reassignable). `константа` (en `const`) = compile-time constant only, and it goes
  with `=`: a run-time `константа T name ← e` is `PARSE010` `runtime_const_retired`
  (write `пусть`); the same holds for `константа размер N ← e` (write
  `пусть размер N ← e`). `константа размер N = 64` remains a static size
  constant. The old English spelling `var` is `PARSE010` `var_retired`
  (write `mut`).
- `ссылка T name ← place` (en `ref T name ← place`) is a re-pointable name that
  reads through to a place: the name may be bound to another place, a write
  through it is `SEM056` `assign_through_ref`, a scalar type takes no marker
  (`SEM008` `scalar_access_marker`), and `копия`/`владение` do not belong on it
  (`PARSE010` `ref_local_value_marker`). Over a bounded buffer —
  `lista<T, [N]>` (en `list<T, [N]>`), upper-bounded ranged lists,
  `lista<b8, [N]>`, `textus[N]` (en `string[N]`), `ascii[N]`, and bounded
  `queue<T, [N]>` / `stack<T, [N]>` — `ссылка` is read-only and borrows
  without copying. Until its last use, a source write is `E1535`
  `write_while_borrowed` and an `владение` move is `E1537`
  `cannot_move_while_borrowed`. The source unfreezes
  after last use, even in the same block. Return requires a `ref` type
  rooted in borrowed parameters or the borrowed receiver (`E1539`
  `ref_view_escape_return`). Escaping stores are `E1832`
  `ref_view_escape_store`. Closure capture is refused (`E1538`
  `ref_view_escape_closure`); closure escape is not analyzed.
  `пусть _ c ← b` inherits and freezes the roots until `c`'s last use.
  Re-pointing (`cur ← other`) requires a source at least as long-lived as the slot.
- `↢` is the await-directed initializer for an ordinary run-time declaration:
  `изменяемый T name ↢ future` or `пусть T name ↢ future`. It awaits a `promissum<T>`
  or `promissum<T ⇥ E>`, binds the resolved `T`, and propagates a compatible
  alternate `E`. It is not a general expression operator and cannot target an
  existing place. `константа`/`const` has no await initializer: compile-time
  constants use `=` only.
- `← await` binds the resolved value, including in array and object
  destructuring declarations. Reassignment and `↤ await` / `↞ await`
  (resolve then convert, with `через` / `⊥`) are planned.
- Use `_` as the type annotation when the initializer determines the type: `изменяемый _ name ← value`
- `пусть _ name ← value` is the inferred write-once local; `пусть T name ← value` is the typed one
- `пусть _ name` (no initializer) is the inferred deferred
  immutable. Assign exactly once before any read.
- Typed `пусть`/`изменяемый` initializers accept `↤` (`пусть numerus x ↤ "42"`):
  the written type is the conversion destination, then the binding is
  initialized. `изменяемый _`, `пусть _`, and untyped destructuring reject `↤` (no
  concrete destination type).
- `константа T x = e` declares a typed **constant**; at the top of a file
  the same declaration is the module-level constant (next section). `=` states a
  compile-time fact, so `e` is evaluated while compiling (literals, arithmetic
  and the other operators on scalars, module constants, earlier constants) and
  must fit `T` whatever `T`'s overflow policy: `константа u8 d = 300` is a compile
  error even for `saturating<u8>`. `константа _ x = 10` infers `int`. The result is
  an ordinary immutable local of type `T`. For a size, `константа размер N = 64`
  is its compile-time form; `пусть размер N ← e` (en `let size N ← e`) is a
  write-once run-time size witness that may appear in type dimensions. It must
  have an initializer; deferred `пусть размер N`, `изменяемый размер N` and
  `ссылка размер N` are not witnesses. The retired `константа размер N ← e`
  spelling is `PARSE010 runtime_const_retired`. `изменяемый` never takes `=`
  (`varia_compile_time_initializer`), and a value that is not known at compile
  time is stored with `←` (`constant_initializer_not_constant`, SEM060).
- Deferred init: `пусть numerus x` or `пусть x` declares an uninitialized immutable
  slot that must be assigned exactly once before any read; a second assignment is
  rejected. The definite-assignment pass (semantic Phase 3a) enforces this.

#### Sharing on bind (`const` is deep)

A plain `←` bind of an aliasing reference container or genus value into a
writable name shares the source value; `копия` and `владение` detach it. This also
applies through an `Option` or alias of a shareable payload. A bounded buffer
from a named place instead requires an explicit acquisition (SEM067), including
for `пусть` targets and `из` field binders; see Values and acquisitions. Binding
a shareable payload from a
read-only source (a `пусть` or `константа` local, or a module constant) into a writable
`изменяемый` name is `SEM065` `const_shared_into_var`; scalars bind by value and
are always legal.

| Binding (target `изменяемый b`) | `пусть` / `константа` / module-constant source | `изменяемый` source |
| -------------------------- | --------------------------------------- | -------------- |
| `изменяемый T b ← a` | SEM067 for a bounded buffer; otherwise SEM065 for a shareable payload; scalars bind by value | SEM067 for a bounded buffer; otherwise accepted — shareable payloads share, scalars bind by value |
| `изменяемый T b ← копия a` (en `copy`) | accepted — `b` is an independent value | accepted — independent value |
| `изменяемый T b ← владение a` (en `own`) | accepted as a takeover; a later use of `a` rejects the bind with SEM057 `unmarked_into_own` | same rule |
| `из a изменяемый x, остаток r` (en `from a var x, rest r`) | per binder, a bounded-buffer field is SEM067; otherwise a shareable field of a read-only source is SEM065 and scalar fields bind by value | per binder, a bounded-buffer field is SEM067; otherwise shareable fields share and scalar fields bind by value; the `остаток` binder holds remaining fields as an anonymous record rebuilt from field reads, so it does not trigger SEM065; the source evaluates once |

- An immutable target never triggers SEM065, but `пусть T b ← a` from a named
  bounded-buffer place is still refused with SEM067.
- An unmarked or `ссылка`/`ref` parameter source is outside SEM065; the borrow
  pass tracks the alias and refuses in-place mutation through it (for example
  `append` on such an alias is SEM020
  `imperativus_operator_method_requires_varia_receiver`). Rebinding the alias
  with `←` is always allowed — `←` rebinds a name.
- `владение` moves an exclusive source immediately (a later use is SEM050
  `use_after_move`); an unmarked or read-only source is tentatively accepted
  as provably dead, and the bind is rejected if the source is used later.

### Module-level constants

A module declares values only as compile-time constants: `константа T X = e` at the
top of a file (en `const T X = e`), for example `константа numerus LIMES = 4096`.
It is the same declaration as the block-level constant above,
with `=` stating a compile-time fact, and it is the only top-level value
declaration. Module-level mutable state does not exist: a top-level
`изменяемый`, `пусть`, destructuring, or a runtime initializer (`←`, `↤`, `↢`) is a
compile error, SEM062 `top_level_binding` — a runtime value belongs in a
function. `изменяемый T X = e` stays `varia_compile_time_initializer`, and a
top-level declaration with no initializer is SEM008 `top_level_initializer`.
`константа _ X = 10` infers `int` as it does for a local.

**Retired spelling.** The module-level static `статический T X = e` (en
`static T X = e`) no longer exists. A statement-initial `статический` followed by an
identifier or `(`, at the top level or in a block, parses as the old
declaration whole and is reported as `PARSE010 static_decl_retired` (args
`keyword`, the spelling written, and `name`; the help names the `константа`
spelling); there is no alias period, and the diagnostic stays. `статический`
followed by anything else is an ordinary identifier. In a `класс` body the
same word is the separate `PARSE010 static_member_retired`; the type-level
member is the constant `константа T X = e` (see Classes). In the postfix callable
modifier slot (after `(...)` and before `→` on functions, methods, closures,
and function types), `статический` (en `static`) is the active allocation-free
callable modifier.

Constants are **immutable and initialized with `=` only**, never `←`.
The initializer must be evaluable at compile time: literals;
arithmetic, comparison, bit, and logical operators on `numerus`, `вещественное`,
and `bivalens` scalars, plus `textus` concatenation; references to other
constants (evaluated in dependency order, so a constant may be used before its
declaration — a cycle is `constant_cycle`, SEM007); and
collection literals (`lista`, tuples, map construction) whose elements are
constants (only their scalar leaves fold). Anything else is
`constant_initializer_not_constant` (SEM060). Decimal widths and `циклический<W>`/`saturatus<W>` values are
not folded, so arithmetic on them is not a compile-time constant today.
Compile-time integer arithmetic is checked (overflow and division by zero are
compile errors: `constant_arithmetic_overflow`, `constant_division_by_zero`),
matching the runner's checked runtime semantics. A value that needs
computation takes a `предвычисление { … }` block (en `comptime { … }`), which runs
during the build; it is legal as the whole initializer of an `=` constant, at
module level or at block level (inside any function, method, closure or entry
body), and as a `класс` field default under any modifier. Anywhere else it is
`SEM064` `praefixum_outside_constant`. The body stands alone: it may read module
constants but not a parameter or local of the enclosing body
(`praefixum_captures_local`), and inside a generic function, method or genus it
may not mention a type parameter (`praefixum_type_parameter`). A block-level body
is evaluated like a module constant; an inner `предвычисление` constant runs before
the one that contains it, and a cycle through a site is `constant_cycle`.

**Build-time file embed, `встрой` (en `embed`).** An `=` constant at
module level or block level, or a `класс` field default under any modifier
(`константа` constant member, `пусть`, `изменяемый`), may take `встрой "path"` as its initializer
instead of an ordinary expression:
`константа textus LICENSE = встрой "LICENSE.txt"`. `встрой` is contextual (the
parser claims it in expression position when directly followed by a string
literal; any other use of the spelling is an ordinary identifier). Lowering
admits it only as the whole initializer of such a constant or field default;
anywhere else (`x ← встрой "p"`, a call argument, a `верни` value) it is `SEM061`
`insere_outside_constant`. The path is package-relative, resolved against the nearest ancestor `фабер.toml` (or the source file's own directory when none exists); an absolute path or a `..` escape is rejected, and a missing file is a compile error. The file is read once, at build time — it is a build input, like the source itself. The declared type decides how the bytes land: `textus` requires valid UTF-8 and fails to build otherwise; `lista<b8>` reads the raw bytes unconditionally. The result type follows the slot: a `_` slot, or no slot, is `SEM061` `insere_type_required`, and any other concrete slot type is `insere_type_invalid`.

### Functions

- Generic lists put type parameters before sizes; a type parameter after a size is `type_param_after_magnitudo`. Float constraints use `вещественное F` (en `float F`); this [types] word is a marker only before an identifier, so `<float>` alone is a type parameter named `float`. Decimal constraints use `десятичное D` (en `decimal D`, witnesses `d64` and any concrete `decimal[W, S]` / `decimal[S]`; bare `decimal` and non-decimal types are refused with `decimal_param_type_arg_not_decimal`). Integer constraints use `знаковый I` (en `signed I`, witnesses concrete `знаковый[W]` for `W ∈ 2..=65535`, including `i8`/`i16`/`i32`/`i64`/`i128`/`i256`/`i512`) and `беззнаковый U` (en `unsigned U`, witnesses concrete `беззнаковый[W]` for `W ∈ 1..=65535`, including `u8`/`u16`/`u32`/`u64`/`u128`/`u256`/`u512`); bare `знаковый`, `беззнаковый`, and `int`, plus policy and ranged integers, are refused (`signed_param_type_arg_not_signed`, `unsigned_param_type_arg_not_unsigned`). Raw-bits constraints use `биты B` (la `bits` too, witnesses `биты[1]`..`биты[64]` including `b8`..`b64`; others are `bits_param_type_arg_not_bits`). Like `вещественное`, they are markers only before an identifier. Numeric parameters allow type defaults (`= f32`, `= d64`, `= i32`), not `реализует` bounds. Defaults must trail (`generic_default_not_trailing`).
- The `выход` function modifier takes an identifier or a non-negative integer literal; the entry-point `выход` (below) takes an expression.

### Statement and callable bodies

`if`/`elif`/`else`/`while`/`for`/`case`/`default` (including bound patterns
and guards), and named `fn`, `kernel`, and class methods after the full signature,
take a block, `then <stmt>` / `тогда <stmt>` (one full statement), or `∴ <expr>` (exactly one
expression). The latter means `then return <expr>` (`тогда верни <expr>`);
void return is `then return` / `тогда верни`, not bare `∴`. Explicit bodies
precede bodyless exemptions. `catch`/`поймай` ownership and positions are unchanged.

Value-producing `reduce` (including glyph and carried forms), `sort`, and `скан`
take a block or `∴ <expr>` = `{ return <expr> }`. Sort's key body is optional;
scan's head clauses remain required.

### Closures

Closure syntax is unchanged: `∴ <expr>` or `∴ делай { ... }` (en `∴ do { ... }`); bare `{ ... }` is not a closure body.

- Return syntax: `→` declares the normal success type. A bodyful function with no `→` is effect-only (`vacuum`) and must not contain `верни`. A statement-bodied closure (`делай { ... }` or legacy block body) must also spell `→ T` before it can use `верни`; expression-bodied closures may infer their result from the expression.
- Recoverable alternate-exit syntax: `⇥` declares the error-channel type. It can appear after `→ T` or alone on an effect-only failable function or closure. A closure body that uses an escaping `брось` must declare its own `⇥ E`; it cannot inherit the enclosing function's error channel. A local `делай { ... } поймай err { ... }` may catch `брось` without an enclosing `⇥`. A failable function call (`→ T ⇥ E`) inside a `⇥`-declaring function propagates to the function's alternate exit without a `делай`/`поймай` wrapper, mirroring how bare `↦` conversio and `брось` throws already behave; the call lowers to Rust `?`. A closure must still declare its own `⇥` to propagate a failable call — the enclosing function's error channel does not cross the closure boundary.
- In a signature, `⇥` only ever names an error type (`→ T ⇥ E`). It never carries a value. The error type named after `⇥` is the payload; the value that actually travels is the compiler-owned carrier `erratum<T>` (en `error<T>`), a builtin generic genus with one field `payload: T`, in the same wrapper family as `promissum<T>` and `cursor<T>`. `⇥ T` means the channel carries `erratum<T>`, and `⇥ erratum<T>` is written only for a nested carrier (mechanical expansion, no special diagnostic). `поймай` (en `catch`) binds the payload `T`, never the carrier, and a form that binds the carrier is not built. The catch-all channel is `ignotum` (en `unknown`), which accepts every error with no `@ conversio` row and needs the ordinary narrowing to read back, while `любой` (en `any`) is the reduction keyword and stays a non-canonical alias of the same primitive, never the catch-all spelling. An `@ conversio` row is written on the payload types and is one direct (source, destination) pair.
- Parameter access markers live in the type position: `ссылка`/`ref` (read), `изменяемый`/`mut` (mutate), `владение` (consume), and `копия` (duplicate then own). The retired parameter-prefix slot is not part of the grammar; `из`/`from` remains the import/iteration/extraction token identity.
- Call-site access markers: an argument passed to a parameter declared `mut` / `владение` / `копия` carries the same marker at the call (en `mut` `владение` `копия`; la `in` `владение` `копия`), as in `bump(mut a)`, `eat(владение a)`, `dup(копия a)`; the read marker `ref` (la `de`) is optional and may be written explicitly. This applies to every call of a function with a source signature, top-level or in a class/genus, and to a method's arguments (`obj.run(mut src)`); the receiver carries no marker. Calls through function values and closures are checked against the modes in the function type. Built-in, intrinsic, and provider methods are exempt. The one exception is the `ось` marker: the built-in reductions and row operations (`t.sum(ось n)`, `t.mean(ось n)`, `t.logsumexp(ось n)`, `rms_norm(ось n, ...)`, `layer_norm(ось n, ...)`, `softmax(ось n)`, last axis only) require it, and a bare integer in that position is `SEM057 axis_marker_required`, an `ось` before any other argument is `axis_marker_unexpected`. `ось` is a second kind of marker beside those four: they say how a value is passed, this one says what a number means, and the kind is kept to two words: `ось` for a call's arguments and `size` (la `magnitudo`) for the explicit arguments of a call's generic list (`mk<int, size 4>(xs)`), which says an argument is a size and not a type. `size` follows the same echo rule as `ось`: a callee that declares a `size` parameter is called with the `size` marker, a bare natural, shape or size name in that list is `SEM057 size_marker_required`, and `size` on a callee that declares no `size` parameter is `size_marker_unexpected`. A parameter declares it before its type (`ось int a`), the call echoes it (`t.mean(ось 1)`), and inside the callee the parameter is an ordinary `int`; `ось n` names the axis that is reduced over. The explicit form `reduce через sum from t at [i, j] шаг i` names the axis that is kept. A missing marker is `SEM057 call_marker_missing`, a different marker is `call_marker_mismatch`, and a marker on a read-only parameter (other than `ref`) is `call_marker_on_read_only`. A temporary passed to a `mut` parameter is `SEM020 mut_argument_not_writable`; a fresh value is accepted for `владение` and `копия` with the matching marker. Call-site `копия` is a plain echo of the parameter marker. Parameters take no `var`/`const`; the marker says what the callee may do. An unmarked or `ref` parameter is read-only, a `mut` parameter writes the caller's value (a `mut` tensor parameter may also be rebound whole by `←` on the host; inside a kernel use `⇇`), and an `владение` or `копия` parameter is always writable by the callee (method call, field store, reassignment, element store; an `владение` tensor parameter may be rebound whole). Only a whole local binding may be passed as `владение`: a field or element, an unmarked parameter, a module constant, or an `для` binder is `SEM057 own_argument_not_local_binding` / `own_argument_unmarked_parameter` / `own_argument_module_constant` / `own_argument_loop_binder` (`копия b.xs` is fine and does not kill `b`). After `eat(владение a)` the name `a` is dead: a later use is `SEM050 use_after_own`, blamed on the call argument (an unmarked source gets a copy suggestion); `moved_in_loop` and `moved_name_captured_by_closure` cover loops and closures; an exclusive (`владение`/`копия`) source keeps `use_after_move` at the later read; a fresh value (`eat(владение make())`) is always fine.
- Post-name marker on fields: `опциональный` (optional slot; retired on params)
- `остаток` marks rest parameter
- Ordinary `функция` declarations and genus methods require bodies. Signature-only methods belong in `интерфейс`. The one exception is a top-level `функция` or a genus method marked `@ нестабильный`, which may omit its block (see `nondum_functio_decl`, `nondum_method_decl`).
- `ошибки NAME` is a legacy runtime-injected `ignotum` local, and `бросает` is a legacy marker with no current semantic effect. Neither declares the typed alternate-exit contract. New failable APIs should use `⇥ E`; whether either legacy modifier should survive is unresolved.
- Compact closure block bodies must use `делай { ... }`; a closure-local `делай` body may attach `поймай`, but cannot use postfix `пока`.

### Classes

A `класс` is a struct with methods. It holds data, its methods act on that
data, and it satisfies contracts through `реализует`. It is not a self-contained
object that owns its own construction and process: a value is built with a
construction literal (`Genus { field ← value }`).

- **No class inheritance.** Inheritance was removed: there is no `sub`
  (extends) clause and no `abstractus` genus. Shared behaviour comes from
  contracts (`интерфейс` + `реализует`) and from composition — a field holding
  another value. The old spellings are rejected with a migration diagnostic.

- **No static methods.** A `класс` declares instance methods only. A function
  about a type is a top-level function in the type's file, reached through the
  import alias. A type-level member is a `константа` constant, never a method.
- **A newtype is a one-field `класс`.** There is no separate newtype
  declaration. Units that need arithmetic wait on operator overloading.
- **No macros and no user derive.** What you read is what runs. Code
  generation, when a project needs it, is an external step before the build.
- **No extension methods and no retroactive conformance, for now.** A type's
  methods and its `реализует` contracts are declared on the type itself. Code
  elsewhere cannot add either. Allowing it would need coherence rules, and is
  revisited together with the contract features that are deferred.
- **Contract bounds on type parameters.** `функция maior<T реализует Orderable<T>>(T a, T b) → T`
  bounds a *callable's* type parameter to witnesses that declare that
  contract. Several bounds on one parameter join with `∩` only
  (`<T реализует Orderable<T> ∩ Equatable<T>>` — never a comma there; a comma
  starts the next parameter). The bound is checked, and its methods become
  callable inside the bounded body, only on a `функция`/method type parameter
  (`generic_bound`); the same clause parses on a `класс`/`тип`/`объединение`/
  `интерфейс` type parameter but is rejected there
  (`implet_bound_on_type_declaration`) — those declarations state contracts
  through the genus's own `реализует` clause instead (below). Every generic
  contract is written with its type arguments in full — `Orderable<Persona>`,
  `Orderable<T>` — never a bare name (`implet_contract_arity` on a mismatched
  count). Satisfaction stays nominal: a witness must declare the bound
  itself.

- **Copy with changes.** `Genus { field ← value, … } из source` builds a new value: the braced fields override, and every other field is copied independently of `source` (a collection or nested value is duplicated, not shared). Both `Genus { … }` and `Genus { … } из source` are legal only where every instance field of `Genus` is visible (`SEM063` `member_private_construct` / `member_interna_construct` if any field is `@ privata` outside the defining module or `@ interna` outside the defining package). `из` must start on the closing `}`'s line — a line-leading `из` is instead the extraction statement (`из p пусть x, y`). Exactly one source is legal (`construction_source_repeated` on a second same-line `из`); the source must be the same genus type as the constructor. A labelled record takes the same suffix (`record<label: T, …> { field ← value } из source`, or a bare `{ field ← value } из source` at a destination record type): the source must be the same record type, every omitted label is taken from it, and unchanged tensor and collection fields are **shared** with the source rather than duplicated (record fields are read-only, so the sharing is not observable). `раскрой` was removed from construction literals; it stays for lists and calls.

### Kernel declarations

The canonical kernel declaration uses the `ядро` head (en `kernel`), not
`функция` (operator ruling 2026-10-30):

`ядро name<T>(T value) ослабленный → T { верни value }`

`kernel_decl` takes the ordinary function name, generic parameters and parameter
list, then function modifiers, at most one `kernel_mode`, the optional `→`
return and `⇥` error clauses, and a required body. The mode is `ослабленный` or
`небезопасный` (en `relaxed` or `unsafe`); omission selects the default tier. The
former `фрагмент` mode is retired: `kernel name(...) фрагмент` and legacy
`@ kernel фрагмент` / `@ kernel { фрагмент = true/false }` (la `nucleum` forms) are
rejected as `PARSE018:nucleum_fragment_mode_retired`. Use `kernel` for a
dispatchable entry or `fn` for a shared helper. A standalone `@ фрагмент` is
an unrelated annotation and remains unknown unless a user contract declares
and binds it.

The head reuses the existing `ядро` keyword identity in every reader locale.
It is claimed contextually only before a declaration-name/header shape:
ordinary identifier uses and `ядро(...)` calls are not reserved. Visibility,
`@ радикс` and other annotations still stack before the head. `@ conversio`
(en `@ conversion`) must accept that head or refuse it by name. There is no
post-signature `функция name(...) ядро` form. The keyword and legacy heads
describe the same function internally, with the existing kernel flag, tier,
parameter syntax, lowering and target contracts; this adds no HIR family,
launch form or capability.

**Accepted legacy form:** `@ ядро` followed by `функция` (en `@ kernel fn`),
including its tier forms, remains accepted. Ordinary formatting
preserves the chosen head; only an explicit format/convert normalization may
rewrite the annotation form to the keyword head. A declaration carrying both
the kernel annotation and the keyword head is a named error, never a silent
merge.

A kernel runs at one of three ordered safety tiers (operator ruling 2026-10-28).
`ядро name(...) { ... }` is the default tier.
`ядро name(...) ослабленный { ... }` (en `kernel name(...) relaxed { ... }`) adds
approximate `/` and `sqrt`, fast transcendentals, flush-to-zero and float
reassociation. `ядро name(...) небезопасный { ... }` (en
`kernel name(...) unsafe { ... }`) includes `ослабленный` and also drops the index
checks the compiler cannot prove, so an out-of-range access is undefined
behaviour. The mode words are contextual to the kernel signature (or to the
accepted legacy annotation); `relaxed` and `unsafe` remain ordinary identifiers
elsewhere. A second tier word is `duplicate_nucleum_tier`, an unknown word
`unknown_nucleum_tier`, and a tier on anything but a kernel function
`nucleum_tier_non_kernel`.
`фабер run --safe`, `фабер build --safe` and `safe = true` under `[device]` in
`фабер.toml` run every kernel at the default tier; they can only lower a tier
and no environment variable controls them.

**Kernel range proofs.** In `thread lane`, a coordinate for extent `E` is in
`[0, E − 1]`. A size-generic local keeps `[0, E]`; its `i32` fit is a launch
condition. `for range a ‥ b step s` gives `[min(a), max(b) − 1]` when `s ≥ 1`
is proven: a positive step only skips values. A lane body's own extent proves
its size generic positive; other unproven steps stay unknown. Arithmetic keeps
symbolic bounds and records portable-envelope conditions. A size divisor is
nonzero only inside a lane domain carrying that extent; otherwise the existing
divide-by-zero refusal remains.

### Annotations

Legacy tier annotations are `@ ядро ослабленный` and `@ ядро небезопасный` (en
`@ kernel relaxed` and `@ kernel unsafe`). Empty braced kernel records remain
valid. The retired fragment forms (`@ kernel фрагмент` and
`@ kernel { фрагмент = true/false }`, with corresponding `ядро` spellings)
produce `PARSE018:nucleum_fragment_mode_retired`; use `kernel` for dispatch or
`fn` for shared helpers. A standalone `@ фрагмент` is an unrelated annotation
and is unknown without a user contract; graphics stages use manifest-bound
annotation contracts.

The `lane` clause of the legacy `ядро` annotation (`@ ядро lane "x"`,
braced `@ ядро { lane = "x" }`) was removed (K7): the compiler rejects it
with `nucleum_lane_removed`. The sugar accepts a tier modifier; the braced kernel record is empty. `@ радикс lane` is a different annotation
and is unaffected.

Braced annotation records (`@ optio { binding = verbose, ... }`)
are canonical and compression-safe. Unbraced annotations are line-sensitive,
non-compression-safe sugar that consumes through `NEWLINE`; the newline is part
of this sugar grammar, not a general Faber statement separator. A compressor may
rewrite promoted families only when their named-field mapping is known. It must
otherwise preserve the line break or reject compression. Promoted sugar and
braced forms lower to the same `HirAnnotation` records. Unpromoted positional
families preserve raw arguments and do not yet have a lossless braced expansion.

The current Radix parser still accepts only a fixed token subset in unbraced
payloads and ends them with declaration-boundary heuristics rather than `NEWLINE`.
Those are implementation mismatches with this specification, not alternate
language rules.

**Annotation contracts:** `@ annotation` (la `@ annotatio`; optionally `@ annotation { target = fn }`)
marks a top-level `класс` as a compile-time annotation contract. Ordinary genera
are not annotation schemas. Applications use `@ ContractName { field = constant }`
and resolve through local declarations or imported file-interface exports.
Resolved applications lower to `HirAnnotation` with `contract_id: Some(DefId)`
and constant field values. A contract defaults to `target = fn` and may opt in
to `target = field`; attaching a `target = fn` contract to a class field is
refused. Payload scalars are `textus`, `numerus`, `вещественное`, and `bivalens`
(optional via `опциональный` or `T ∪ nihil`). Web, HTTP, controller, and framework
route families are not compiler-owned; they are built as libraries, from
annotation contracts or on top of `@ ответ`. The one exception is
`@ ответ` itself: it is the compiler-owned serving half of `вызов` (see
Capability Calls).

User annotations are metadata and never change what a program means. A contract
bound in its declaring library's target manifest may select that target's
emission form for the annotated declaration. Any other annotation that changes
compilation is compiler-owned. Unbound contracts, and every other target, stay
metadata only. Compiler-owned annotations that change compilation include
`@ json`, `@ ответ`, and `@ радикс`.

**JSON genera:** `@ json` on a `класс` is a compiler-owned data-model contract,
not a generic annotation schema. Fields must be JSON-safe (`textus`, `ascii`,
`numerus`, `вещественное`, `bivalens`, `instans`, `nihil`, `lista<T>`,
`tabula<textus, T>`, nullable `T ∪ nihil`, or another `@ json класс`). Field
metadata `@ json { имя = "wire_name" }` changes the emitted object key used by
`value ↦ valor`, `value ↦ json`, and `json ↦ Genus`; JSON text remains a Norma
wire operation such as `json.pange(value ↦ json)`.

- `@ радикс` is **compiler-reserved**: every form under it is compiler-owned
  metadata, not an application surface, and may change with the compiler.
  The historical morphology-stem meaning is retired; morphology remains a
  source naming discipline, not compiler-generated conjugation. The family
  (`radix_annotation` plus the braced records) is:
  - `@ радикс lane "air"` / `"mir"` / `"hir-direct"` (braced
    `@ радикс { lane = "air" }`) on top-level functions for explicit
    compiler-lane routing; unsupported lane/target combinations reject with
    diagnostics instead of being ignored.
  - `@ радикс backward "name"` on an `air`-lane function names the generated
    reverse-mode gradient companion; it is valid only paired with
    `lane "air"`. An `air`-lane function may call `table.gather(ids)` with a
    run-time rank-one `tensor<u32, [n]>` ids operand (static `n`); an
    out-of-range id is a run-time error, never clamped, and the companion's
    table gradient is the compiler-generated scatter-add, so repeated ids
    accumulate and unselected rows stay zero.
  - `@ радикс тип T изменяемый A B …` (braced `@ радикс { param = T, allowed = A, … }`)
    restricts the type parameter `T` of the annotated declaration to the listed
    domain.
  Any other directive after `@ радикс` is rejected (`unknown_directive`).
- `@ verte` defines codegen transformation (method name or template)
- `@ нестабильный [TARGET] ["REASON"]` marks a declaration as present in an interface but unavailable for the target; without a `TARGET` it is unavailable on every target. On a top-level `функция` or a genus method the block may be omitted (`@ нестабильный "pending host dispatch"` then the signature alone): the function is declared, exported and re-exported, any use of it (a call, a call through an imported namespace or name, or the function taken as a value; for a method, a call through an instance, `self`, or an imported genus) is refused with `SEM017 nondum_function_for_target`, and no backend emits it; the genus's other methods are unaffected. A signature-only `функция` without `@ нестабильный` is `PARSE012`
- `@ cli "NAME"` marks an `начало` entry as a CLI program
- `@ imperium "NAME"` marks a function as a CLI command entry point
- `@ optio NAME ...` defines a CLI option; use `тип bivalens` for boolean flags
- `@ operandus [остаток] TYPE NAME ...` defines a CLI positional argument
- `@ futura` and `@ cursor` are retired posture annotations (`PARSE010 future_annotation_retired` / `cursor_annotation_retired`); write `асинхронный` / `генератор` after the function parameters.
- Callable posture words are recognized in the signature slot after modifiers and
  before `→`/`⇥`/body: `асинхронный` (async), `генератор` (generator), or both in that order
  (`асинхронный генератор`, async generator); bare means synchronous finite, and the reverse
  order (`генератор асинхронный`) is refused by name. (`генератор T` is a synchronous generator: a call to it has type `cursor<T>`,
  not `lista<T>`; collect with `gen() ↦ lista<T>`)
- `@ публичный` marks a declaration for the file's importable (export) surface; `@ interna` marks it package-internal (same-package importable only); `@ privata` is an explicit module-private marker. Unmarked top-level declarations are module-private by default; a declaration mixing distinct visibility tiers is rejected with `SEM019` (`conflicting_visibility`)
- `@ protecta` is reserved and rejected with a semantic diagnostic; it has no package, subclass, or sibling-file visibility meaning
- `@ doc` is not an annotation. Comments are the documentation: a line comment attaches forward to the declaration it precedes, and there is no doc marker.

- `реализует` = implements (conformance to an `интерфейс` contract), written
  with the contract's type arguments in full
  (`класс Persona реализует Orderable<Persona>`).
- Every `класс` member declares exactly one of `пусть` (en `let`) / `изменяемый` (en `mut`)
  / `константа` (en `const`); there is no default — an unmarked field is a parse error: PARSE010
  `field_modifier_missing` (D5c). The `объединение` shared-field position
  (`union_member`) keeps today's unmarked form (fork F7 held).
  `пусть T x`: per instance, set only in
  a construction literal (`Genus { field ← value }`), never reassigned;
  `Genus { … } из p` copies it unchanged, independent of visibility
  (`@ privata` + `пусть` is legal). `изменяемый T x`: per instance, reassignable.
  `константа T X = …` (en `const T X = …`): the type-level constant, one per type,
  compile-time and read-only, with the same `=` initializer as a module or
  block constant (foldable expressions, `предвычисление`, `встрой`). It is read
  through the type name (`Tab.X`); a store to it, through the type name, `сам`
  or an instance, is `SEM020` (`assignment_to_const_member`), a missing `=` is
  `PARSE010` `const_member_requires_initializer` and `←` is
  `const_member_assign_initializer`. A write to a
  `пусть` field outside a construction literal is `SEM020`
  (`assignment_to_fixum_field`). The retired `статический` (en `static`) member
  word is `PARSE010 static_member_retired` (there is no alias) and `ссылка` (en
  `ref`) is `ref_field_refused`. The former `nexum` field modifier is removed
  and rejected with a migration diagnostic.
- `класс` members are public by default. `@ privata` on a member is module-scoped: accessible to the type's own methods, same-file functions, and co-located `+++ фабер test` sections, and hidden outside the defining file; `@ interna` is package-scoped: accessible anywhere in the defining package and hidden outside it. A construction literal `Genus { … }` and update `Genus { … } из p` are legal only where every instance field of `Genus` is visible (so external callers cannot bypass module-level constructors or update a public field while leaving private state stale). Reading, writing, calling, or constructing with an inaccessible member from outside its allowed scope is `SEM063` (`member_private_read`/`_write`/`_call`/`_construct`, or `member_interna_read`/`_write`/`_call`/`_construct`); `@ публичный` on a member is a redundant-annotation warning `WARN028` (`redundant_member_publica`), an error when warnings are denied.
- A type may refer to itself: `объединение Expr { Adde { Expr sinister, Expr dexter } }`
  and `класс Nodus { Nodus ∪ nihil next }` need no keyword and no box type.
  Values have reference semantics, so the indirection is implied; a backend
  that stores fields inline inserts it on the fields that close a type cycle.

### Interfaces


`интерфейс` is the **contract** construct: signature-only methods for `реализует`
(gerundive of *implere* — that which must be fulfilled). Import namespaces are
`.fab` file boundaries; exported declarations live at file top level.

A contract has no default method bodies. Default bodies would make a contract
an abstract base class without fields. Behaviour shared by every implementer
is a top-level function that takes the contract type. Contract inheritance (a
contract that requires another), associated types, and retroactive
conformance are deferred.

**The one ordering contract, `Orderable<T>`.** Norma declares it (`norma:order`) as an ordinary `интерфейс` with one method, `compare(T other) → numerus`: negative, zero, or positive when `self` sorts before, with, or after `other`. A `класс` opts in by naming itself (`реализует Orderable<Persona>`); satisfaction stays nominal. The compiler recognizes the contract by a mark on its declaration, never by its name: `@ радикс contract "ordering"` (C2). That mark is what lets the contract drive language-level behaviour a plain `интерфейс` cannot: **`≺ ≻ ≼ ≽` on a conforming type call its one `compare`**, so the glyphs and `compare` can never disagree; **`numerus`, `вещественное`, `textus`, and `instans` conform without any code** (integers by value, floats by IEEE 754 totalOrder so NaN sorts above every number — the bare comparison glyphs on `вещественное` stay IEEE, where NaN compares `ложь`; text by Unicode code point; instants by time); and **tuples order lexicographically** when every element conforms. There is no contract tower and no default method: a bound generic uses the contract the same way, `функция maior<T реализует Orderable<T>>(T a, T b) → T`. `@ радикс` stays reserved for compiler-owned metadata; an application must not write it, and today `"ordering"` is the only recognized role.

### Type Aliases


### Enums


`перечисление` (an enum) and `объединение` (a tagged union) are **data only**: a
`функция` member inside either body is a parse error (`sum_type_function`,
recovered so parsing resumes at the next member), and an `реализует` clause on
either header is a parse error (`sum_type_implements`) before the body is even
read. Shared behavior over an `перечисление`/`объединение` value is an ordinary
top-level function that takes the type, the same posture `интерфейс` already
uses for contract default bodies.

An `перечисление` converts without user code. A member's discriminant is the
authored number, or the previous member's number plus one; the first member
defaults to `0`. A string-valued member has no discriminant.

- `Ordo ↦ numerus` — the member's discriminant; infallible.
- `numerus ↦ Ordo` — the first member whose discriminant equals the value;
  failable when none matches (`⊥` default, or `textus` propagation).
- `Ordo ↦ textus` — the member's name; infallible.

Other conversion pairs involving an `перечисление` fall through to the ordinary
`unsupported_conversio` rejection.

A registered `@ conversio (A, B)` also serves `a ↦ B` for a program's own
error types (see Annotations): a direct (source, destination) pair only, never
auto-composed into a chain, and a missing row fails closed.

### Tagged Unions


Shared fields come first, before every variant. The first shared field must open
with an annotation — `@ commune` (en `@ shared`) in practice — and the fields
after it join the same region with or without one; a bare `T name` before any
annotation reads as a variant. A variant may not redeclare a shared field
(`union_variant_redeclares_shared_field`).

Variant lists are an item list: comma required between variants, forbidden
after the last. Payload fields inside a variant are a declaration block
(genus-style, no commas).

**Union overlap access:** a call, read, or write on a field/method name
through a union (`объединение` or `∪`) value type-checks when **every**
constituent exposes it with the **same declared type**, then dispatches per
the value's actual member at runtime — access is not restricted to a common
supertype shape. A constituent that lacks the name is `union_member_not_common`;
when every constituent has it but the declared types disagree, it is
`union_member_differs` (each constituent's type is named in the diagnostic).

### Relational Schemas (experimental)

**Experimental** — owned by the `census-types` goal; the surface may change.
`схема Name { столбец T name … }` declares an application-owned relational
heading for database results. It names only the columns the application reads;
extra source columns stay invisible. Each `столбец` row takes a type (use
`T ∪ nihil` for a nullable column) and a name, with an optional
`: sourceName` alias mapping the public column to a source column (absent means
identity). Column rows are a declaration block (no commas), and each row starts on its own line (a second `столбец` on the same line is `schema_nested_column`). A schema has no
methods (`schema_method`), no `реализует`
(`schema_inheritance`), and no nested columns (`schema_nested_column`); each is
rejected at parse time.

### Identifier Naming

Faber has no globally reserved words. Keyword ownership is contextual per
spelling: a keyword claims only its owning grammar slot. Every user-chosen
name slot accepts every keyword spelling — declaration names, parameters,
members, binding targets (`константа`/`изменяемый`/`пусть` patterns and captures),
import aliases, and loop/iteration bindings. Type-name slots stay out.

Outside a spelling's owning contexts, that spelling may be an `IDENTIFIER`.
An owning context may itself be effectively global when its production
applies everywhere a statement or expression may begin. Builtin claims
(`читай`/`строка`/`формат`/`vacua`, value literals `истина`/`ложь`/`нуль`/`NaN`,
the receiver `сам` (`self` in `en`), and the scribe family at statement start)
are defaults, not reservations: a live value binding of the same spelling wins
in scope. Inside a method, binding the receiver spelling shadows `сам` with
`W0038`; outside a method, unbound `сам` reports `E0615`.

Radix still emits globally reserved tokens for some spellings and selectively
reinterprets them as identifiers. That is transitional implementation behavior;
it does not replace the contextual language rule above.

Mixed-case lower-initial names are syntactically accepted but not
Faber-preferred for language, stdlib, host routes, or compiler-owned intrinsic APIs.
Prefer one word. If one word cannot carry the meaning, use snake_case only in
rare cases. If neither shape works, the method probably does not belong in the
core surface unless it is critical. Stdlib encode/decode uses the
mechanical verb trio `pange` / `solve` / `tempta` across modules. The public
text library is `norma:text`.

Built-in words are lower case and translated per locale: keywords, built-in
types, methods, reduce operators and the conversion policy words (the `через`
hints `hex` / `bin` / `oct` / `be` / `le` / `code` and the rounding words
`floor` / `ceil` / `half_even` / `trunc`) are all lower-case spellings owned
by the installed pack's lexicon. Union variants are TitleCase. Enum member
case is the author's choice.

### Modules (`модуль`)


`модуль NAME` (en `module NAME`) optionally names the file. It is legal only as the file's very first declaration, before any import or other statement, and at most once (a second `модуль` is `module_declaration_duplicate`; one that is not first is `module_declaration_misplaced`). The spelling is contextual: `модуль` is claimed only in that leading, statement-initial position immediately followed by an identifier, so it stays an ordinary identifier everywhere else (a field, a local, a parameter named `модуль`).

The declared name does two jobs. It is the file's **default import name**: `импорт из "library:geo"` binds `geometria` when that file declares `модуль geometria`, instead of the last path segment. Two imports that would default to the same name are a compile error; alias one with `как`. There is no warning when the declared name differs from the file's own name — the name is never visible on the import line — but an explicit alias (`импорт из "library:geo" geo`) is always available.

It is also the **module doc anchor**: the comment block directly above `модуль` (with no blank line between) is the file's module documentation, replacing the older "first block in the file" rule. A file without `модуль` keeps today's behaviour on both counts: the default import name is the last path segment, and the leading comment block attaches forward to whatever follows it.

### Imports

Canonical source-string imports use the module's path-derived default name or introduce a chosen binding with `пусть`; selective members use the ordinary flat object-pattern shape:

```fab
importa ex "hono" sit Hono
importa ex "norma:chorda"
importa { ex = "norma:json/solve", ut = solve_mod }
importa ex "norma:consolum" sit consolum
# Kernel manifest glob.
importa ex "faber:*" sit faber
# Selective imports (values and types).
importa ex "norma:consolum" sit { dic ut output, funde ut output_bytes }
```

`импорт из "path"` binds the module under its default name; `импорт из "path" пусть name` chooses the module binding. A name that equals the default may be omitted. The brace form binds exported members into local bindings; an `как` alias changes only the local name. The parser accepts the older unmarked name, `NAME как X`, `* как X`, and `константа` member-selector tails for one migration window; formatting writes the canonical `пусть` forms.

A record import needs its `из = "…"` source (`missing_import_source`), and `все` cannot be combined with `имя` or `как` (`mixed_wildcard_and_named_import`).

The five record field names are reader-pack keywords like the rest of the surface: the `en` reader spells `из`, `видимость`, `имя`, `как` and `все` as `from`, `visibility`, `name`, `as` and `all` (`import { from = "norma:text", name = text, as = t }`), and every other pack spells them with its own words. A field word from another locale is `PARSE050 wrong_locale_import_field`, not `unknown_import_field`.

The `privata` import marker was removed (VM-U3); an import without a marker does not re-export, and `публичный` is the re-export marker. Missing named binding defaults to the last import path segment when it is a valid, non-conflicting identifier. If the inferred name is invalid or collides with an existing top-level binding, use `пусть` with an explicit module binding.

**Selective imports** create ordinary immutable local bindings. The pre-`как` identifier names an exported member in the imported file; the post-`как` identifier is the caller-owned local binding; the imported file interface supplies the complete type. A member may be a value (a function or constant) or a type declaration; the syntax is the same for both. The bindings obey ordinary local-binding rules (duplicates, shadowing, lints), are locale-resolved through the imported module, and are never re-exports. Wildcard members cannot mix into the list.

`импорт из "фабер:*" пусть фабер` is kernel-specific sugar: the glob lives
inside the import path string and expands the released binary's kernel manifest
into `фабер.<module>.<verb>` calls. It is not a wildcard re-export and does not create a runtime aggregate value.

---

## Types


- Declaration parameters (`genericParams`) and applied arguments (`typeArguments`) are distinct grammar categories. Applied arguments admit nested types and static `figura` values. `typeArguments` still admits `NATURAL`.
- A call-site argument list (`callTypeArgs`) carries each explicit size argument behind the `size` marker (la `magnitudo`), the way the call echoes `ось` and `mut`/`владение`/`копия`: `take<size 2, size 2>(a)`, `construct<int, size [4]>(xs)`, `f<size n>(x)`. The grammar still parses the bare forms (a natural, a bracketed shape, a dimension term such as `n + 1`) so the checker can name the missing marker: a bare natural, shape, dimension term or caller `size` name in a call list is `SEM057 size_marker_required`, and a `size` argument on a callee that declares no `size` parameter is `SEM057 size_marker_unexpected` (one past the declared `size` parameters is an arity miss, `wrong_number_of_type_arguments`). The list binds by marker: a `size` argument binds the next `size` parameter of the callee and an unmarked argument the next type parameter, the two cursors advancing independently, so `mk<int, size 4>(xs)` binds `fn mk<T, size N>` and a list of only `size` arguments (`construct<size [4]>(xs)`) leaves every type to inference. The operand decides the binding time: `size 4` and `size [2, 3]` are compile-time witnesses and a shape travels as one argument (`tensor.construct<int, size [4]>(xs)`, checked against its store as a scalar size is: `tensor<int, [5]>` is `SEM010 incompatible_tensor_index`); `size n` of an in-scope integer stays the run-time extent described above, checked at its store; `size D` of a caller `size` parameter forwards it. A shape inside a call list holds natural literals only: a `_` hole, a name, a run-time lift or a nested term in it is `size_shape_dimension_unsupported`, and `size [..]` outside a call's list is `size_shape_outside_call_args`. An unmarked name or `_` stays a type there; the callee decides which type parameter it binds.
- **Generic policy arguments (`через V`).** A declaration may abstract a policy parameter (`policy_param ::= 'через' IDENTIFIER`) with an optional scoped domain and an optional bare-member default (`через P ∈ MyEnum = сумма`, `через P ∈ [a, b] = a`, mirroring `размер N = 4`). A written `∈` domain resolves during lowering to its member set: a named `перечисление` supplies its variants and a written `[a, b]` list supplies its members. Lowering rejects a duplicate list member (`policy_domain_duplicate_member`), an unknown or non-enum named domain (`unknown_type`) and a default outside the resolved domain (`policy_arg_outside_domain`); bounded function calls check concrete arguments for membership (`policy_arg_outside_domain`) and require forwarded policy domains to be subsets (`policy_domain_not_subset`); an unbounded forwarded policy cannot satisfy a bounded parameter. Inside a generic body, a bounded policy parameter supports compile-time dispatch by its bare parameter name (mirroring `размер P`): statement dispatch `сопоставь P { случай a { ... } случай b { ... } прочее { ... } }` (reusing `discerne_stmt` with bare member names, `случай a или b`, `случай _`, or `прочее`; qualified paths, literals, and bindings are `policy_dispatch_pattern_invalid`) and compile-time boolean predicates `P ≡ a` / `P ≢ a` (valid in `если`, value conditionals, and boolean expressions). Member names in dispatch arms and predicates are always bare identifiers checked at definition time against `P`'s domain (`policy_arg_outside_domain`; unbounded `через P` is `policy_dispatch_requires_domain`); `сопоставь P` is checked for exhaustiveness over all domain members at definition time (`missing_cases` unless every member is covered or `случай _` / `прочее` is present; `сопоставь все P` forbids catchalls); and specialization folds `сопоставь P`, `P ≡ a` / `P ≢ a`, and dead branches in concrete clones before host and device codegen. Policy parameters remain non-runtime and keep their value-position refusal (`name_not_value`) outside these dispatch forms. Unbounded callee parameters retain the locale policy vocabulary check. The tensor `rope` and `softmax` policy rows also require forwarded domains to be subsets of their respective admitted words; unbounded forwarding is rejected. A call supplies the policy inside its angle list as `через <word>` (`policy_arg ::= 'через' (IDENTIFIER | '_')`): `call<через sum>(...)`, `call<size K, через asc>(...)`, `call<через V>(...)` forwarding a caller's policy parameter. The hole spelling `через _` is the policy inference hole, carried through generic arguments as an inference variable solved from initializer/expected or call-argument witnesses: an unsolved hole is refused (`SEM008 policy_hole_unsolved`; never falling back to a default), conflicting witnesses are refused (`SEM008 policy_hole_conflict`), a hole in a parameter or return signature is refused (`policy_hole_in_signature`; declare `через P` explicitly), and a bare `_` in a policy slot is `policy_hole_requires_via` directing the author to `через _`, mirroring `size _`. A policy modifier is only ever an angle-list argument; the trailing form `call(...) через sum` is `call_trailing_via_policy`, so trailing `через` keeps its meanings on `↦` / `↤` / `↠` / `↞` conversions, `conversio_tail`, and the `reduce через` / `скан через` / `sort через` heads. Policy words are bare words: `<через ∑>` does not parse as a policy. Tensor method rows fix their own words and order: `x.rope<size D, через interleaved | half>` defaults to `interleaved`, admits `half`, and reports `rope_generic_order` when `<через …>` precedes `<size …>`; `x.softmax<через full | causal>()` and `x.attention<через full | causal>(k, v, scale)` default to `full`. Attention reserves `full` until implemented and requires an explicit `f32` scale. For cached attention, append runtime `i32` arguments `valid_len, query_pos`; K/V shapes set cache capacity. `.rope_half` and `.softmax_causal` are retired (`rope_half_retired`, `softmax_causal_retired`).
- **Indexed operations.** `src.gather(ids)` keeps its one-argument form (row gather over a rank-one `tensor<u32, [n]>` ids operand, result `[n, ..]`). The ruled static-axis forms are `src.gather(ось k, ids)` and `dst.scatter(ось k, ids, src)`: `k` is a compile-time axis of the source or destination, the ids operand is a rank-one `tensor<i32, [n]>` or `tensor<u32, [n]>`, the gather result is the source shape with `dims[k] = n`, and the scatter result is the destination shape. Scatter's default is overwrite, written by omitting the policy (there is no `через replace` / `через set` word); the accumulation policies are the angle-list policy argument, `dst.scatter<через sum | product | max | min>(ось k, ids, src)`. These calls are admitted to AIR with literal axes; a bare first argument or a misplaced `ось` is rejected. The interpreter and clif-jit gather slices in ID order. Scatter visits updates in lane order: duplicate ids under overwrite keep the last lane's update, while reductions fold from the destination. Invalid IDs fault (`tensor gather id N is out of range for table rows V`), never clamp. The KIR device path lowers explicit indexed gather and scatter at any static axis, and the legacy axis-zero `TensorScatterAdd`. Indexed scatter starts from the destination tensor and scans IDs in logical order in each output lane. A separate bounds stage checks IDs even when the result has no elements.
- Bounded `lista`, `queue`, `stack`, `textus` and `ascii` use bracketed capacities, not width markers; bare `queue<T, N>`, `stack<T, N>`, `textus<N>` and `ascii<N>` are `SEM008 capacity_needs_size`, and bare list counts are `SEM008 list_count_needs_size`. The capacity hole is `[_]`; bare `_` is `SEM008 capacity_hole_requires_size`, while `_` in a type slot remains a type hole. Width markers such as `i32` and `f32` stay the separate `widthTypeSugar` production below.
- **Convert hints are not type arguments.** A hint (`hex` / `bin` / `oct` / `be` / `le` / `code`) is a `через` clause on the `↦` conversion, never a further argument of the target type (see Runtime conversion). The retired spellings are parse errors with a pointer at the clause: a hint as a further type argument of a scalar head (`ascii<N, hex>`, `littera<code>`; the wrapped numeric heads `numerus<W, hex>` and `вещественное<f64, be>` are rejected whole as `numeric_wrapper_retired`, see Sized primitives) is `conversio_hint_type_argument`, and a bracketed hint tail after the target (`lista<b8, 16><le>`, `vector<u32, [4]><be>`) is `conversio_hint_tail_argument`. Only scalar heads are checked, so a user type named like a hint stays a legal argument of a collection target (`↦ lista<code>`).
- Type arguments admit the hole forms: `lista<∪>` infers a heterogeneous element union and `tabula<K, ∪>` a heterogeneous value union; `lista<_>` keeps the monomorphic single-inhabitant hole.
- Explicit generic call-site lists use the same `typeArguments` production: `id<_>(x)` is a type hole (equivalent to omitted `id(x)` for a one-param callee), and mixed lists such as `both<_, textus>(a, b)` are legal. Arity stays exact (`both<_>` is still one argument). `∪` in that list is rejected (`explicit_union_type_arg_unsupported`): a callee type param is a monomorphic witness slot.
- `labeledTypeArgument` is the optional label prefix on `кортеж` type arguments only (`кортеж<gx: f32, T>`; mixed labeled/unlabeled legal). A label in a non-`кортеж` list (`f<gx: T>(x)`, `lista<gx: T>`) is a parse error. Absence is the only unlabeled form; there is no `_: T` spelling. Keyword spellings are legal labels under the contextual law (`кортеж<константа: A>`).
- Labels are unique within one tuple type.
- The tuple type is spelled `кортеж<…>`, not `(K1, K2)`. Parentheses already
  mean grouping, function types, parameters, and calls. Every other compound
  type is `name<args>`, and tuple labels come from the same type-argument
  machinery.
- Labels are erased from type identity: `кортеж<gx: A, B> ≡ кортеж<A, B>` for assignment, `≡`/`↦`, unify, and every emitter.
- Bracket index on a tuple requires a literal integer (`i[0]`); every element is reachable by position, labeled or not. Non-literal index expressions stay rejected. Positions are brackets only — no `.0`.
- Member-by-label (`i.gx`) requires that label to be present on the receiver's `кортеж` annotation.
- `кортеж` element slots admit `_` (monomorphic hole, solved element-wise from the single position witness) and reject `∪`. A wanted union element is declared with binary cup (`кортеж<f32, textus ∪ nihil>`). `lista<∪>` / `tabula<K, ∪>` keep heterogeneous-union behavior. Labels compose with holes (`кортеж<loss: _, T>`).
- `запись` type arguments require a label for every element, labels are unique, `_` is admitted as a monomorphic element hole, and `∪` is rejected in an element slot. A `запись` has no positional or bracket access, and it has no structural equivalence with another ratio or a genus; fields are accessed by label only.
- Arrays are written `lista<T>` (unbounded, shipped). Postfix `T[]` is not accepted. `lista<T, [N]>` is the shipped bounded form; see Generic Collections.
- `ссылка`/`изменяемый`/`владение`/`копия` mark ownership on the type they prefix: one union member, or a standalone `∪` hole. There is no grouping parenthesis in type position — `(` opens a function type and nothing else, so `(A ∪ B)` is a parse error (`PARSE001`); write the marker on the member (`ссылка A ∪ B`).
- Two hole kinds share the `holeType` production. `_` is the monomorphic hole ("infer exactly one inhabitant type"); the standalone `∪` is the union hole ("infer a finite multi-member union"). Both are legal wherever a base type is: bindings, returns, params, fields, and type arguments (`lista<∪>`, `tabula<K, ∪>`, `→ ∪`).
- **Lone-`∪` rule:** a `∪` hole consumes the whole type expression — any following `∪` is a parse error (`A ∪ ∪`, `∪ B` rejected, issue `unexpected_cup_after_union_hole`). `_` keeps today's behavior and may still appear as a binary-cup member (`_ ∪ B`).
- **Binary-cup disambiguation:** `∪` between two non-hole types remains the inline value-union operator (`A ∪ B`, nullable `T ∪ nihil`); the hole reading applies only when `∪` stands alone in a base-type position.
- Inline union `T ∪ U` (cup) for ad-hoc value unions; `T ∪ nihil` is the canonical nullable type form (lowers to Option<T>).
- Inline intersection `T ∩ U` (cap) is the nominal type intersection: `type Reversible = Readable ∩ Seekable` names the conjunction, and the implements clause accepts `∩` as the same separator as the comma (`class A implements Readable ∩ Seekable` ≡ the comma list). `∩` binds tighter than `∪` (`A ∩ B ∪ C` is `(A ∩ B) ∪ C`); nested intersections flatten like unions. Intersection operands are nominal-only (interfaces/structs; aliases resolve through) — primitive operands are rejected at lowering. Implements slots admit `∩` only: `∪` or a hole in an implements position is a parse error (disjunctive conformance is not a checkable contract).
- Signature clauses stay explicit: `_` and a standalone `∪` are rejected in return (`→ _`) and error-channel (`⇥ _`) positions; both holes stay legal in local binding slots (`const _ v`, `const ∪ v`).
- Unions are parsed as a flat member list; duplicates and `nihil`-only cases are diagnosed in semantic lowering.
- `опциональный` is a declaration marker (post-name on fields), never a prefix on types.
- Qualified type paths such as `terminus.Terminus` name a type through an
  imported namespace binding. The prefix must resolve to a namespace; the final
  segment must resolve to a type-bearing declaration.
- There is no runtime reflection. Types are compile-time facts. Serialization
  goes through conversion (`↦ json`, `↦ valor`).

Function types enable higher-order function signatures:

```fab
functio filtrata((T) → bivalens pred) → lista<T>
functio compose((A) → B f, (B) → C g) → (A) → C
functio apply((numerus) → numerus ⇥ textus op, numerus n) → numerus ⇥ textus
```

### Primitive Types

| Faber      | Meaning |
| ---------- | ------- |
| `textus`   | Unicode string |
| `textus[N]` | shipped; bounded Unicode string (en `string[N]`); `N` is a compile-time capacity (`NATURAL`, `размер` parameter, static `const size`, or affine/division term). `textus[_]` (en `string[_]`) is the capacity inference hole. Transitional `textus<размер N>` / `textus<размер _>` remains accepted and re-emits as `textus[N]` / `textus[_]`. |
| `ascii`    | ASCII-only string |
| `ascii[N]` | shipped; bounded ASCII string; `N` is a compile-time capacity. `ascii[_]` is the capacity inference hole. Transitional `ascii<размер N>` / `ascii<размер _>` remains accepted and re-emits as `ascii[N]` / `ascii[_]`. |
| `littera`  | en `char`; one Unicode scalar value: a 4-byte value that never allocates (Rust `char`, Go `rune`). Element of `textus` / `ascii` iteration and of `textus[i]` / `ascii[i]` indexing. Grapheme clusters are norma library work, not this type. |
| `forma`    | captured template + params |
| `numerus`  | integer (default `i64`) |
| `циклический<W>` | en `wrapping<W>`; modular word, signed or unsigned (N7e); a store reduces modulo 2^W |
| `saturatus<W>` | en `saturating<W>`; saturating integer; a store clamps at both ends of W |
| `exactus<W>` | en `trapping<W>`; the trapping policy spelled out: the same type as the bare marker `W`, and a store traps when the value does not fit |
| `inf` | the unbounded integer: a width marker in the `numerus` family with no upper or lower bound, spelled `inf` in every locale (no keyword). `inf`, `exactus<inf>`, `циклический<inf>` and `saturatus<inf>` (en `trapping<inf>`, `wrapping<inf>`, `saturating<inf>`) all name this one type; the wrapped `inf` is retired. **Shipped:** the type, big literals, the join, store and conversion rules, exact run-time arithmetic, and the host-only rejections, on the MIR runner, Rust, TypeScript, Go and Python, in part on the Racket (`sexp`) target, and on Haskell as native `Integer`. Swift carries it through `FaberRuntime.Magnus` and fails closed with a named diagnostic on the forms it does not lower; LLVM and Wasm have no unbounded carrier and fail closed with a named diagnostic. Metal, WGSL and AIR never carry it; see The unbounded integer `inf`. |
| `вещественное`  | float (default `f64`) |
| `bivalens` | boolean |
| `nihil`    | null |
| `vacuum`   | void |
| `numquam`  | never |
| `ignotum`  | unknown |

Bare `textus` / `ascii` are unbounded; their bounded forms take one bracketed capacity `textus[N]` / `ascii[N]` (or `[_]` to infer capacity from a same-family witness; transitional `textus<размер N>` / `textus<размер _>` remains accepted during migration). Bare `_` in an angle-bracket count slot is refused by `capacity_hole_requires_size` and remains the type hole in type slots. Bare `ascii` is not a hole.

## Character classification

A `littera` supports zero-argument Boolean methods `.digit()`, `.letter()`, `.space()`, `.upper()`, `.lower()`, `.control()`, and `.ascii()` (English and Latin identity spellings; no underscores). These are methods, not `is` pseudo-types. `.digit()` is Unicode general category `Nd` only (Arabic-Indic and fullwidth digits match; superscript digits and Roman numerals do not); `.letter()` is `Alphabetic`, `.space()` is `White_Space`, `.upper()`/`.lower()` are `Uppercase`/`Lowercase`, `.control()` is `Cc`, and `.ascii()` is exactly U+0000–U+007F.

Capacities and extents are buffer bounds, so their values may arrive at compile time or at run time (`размер` means one
thing everywhere; gpu-reset rule 11). Binding-time support depends on the type and target; see the type descriptions here and the target capability matrix rather than treating run-time bounds as universally unavailable. For dense tensor shapes, an explicit `size` lift can bind an extent at run time, and the extent is checked at the store that observes it. Type parameters, element types, numeric widths, tensor rank and layout, `vector` and `matrix` register shapes, and `atomic<T>` stay compile-time; a whole-shape `_` must still resolve its rank at compile time.

**A byte string is `lista<b8>`**: the list of raw
bytes; it is not a list of numbers, so `lista<b8>` converts to `lista<u8>`
only with an explicit `↦` and never widens to `lista<int>` or `lista<b16>`.
`ascii[1]` is an ordinary ASCII string of
length one (the type of `'x'`), not a separate character type; it widens
implicitly `ascii[1] → littera → textus`, so `s[i] ≡ '\n'` keeps
working across the chain.

A sized numeric type uses `signed[W]` or `unsigned[W]` (la `signatus[W]` or `беззнаковый[W]`), with bare shorthands `i8`/`i16`/`i32`/`i64`/`i128`/`i256`/`i512` and `u8`/`u16`/`u32`/`u64`/`u128`/`u256`/`u512`; non-byte widths pack into row-padded 32-bit tensor words. Other bare markers are `d64`, `inf`, `f16`, `bf16`, `f32`, and `f64`. The three policy words wrap a marker and keep their `<W>` argument:

| Family | Markers | Invalid example |
| ------ | ------- | --------------- |
| `циклический<W>` | `i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64`, and `inf` (the same type as `inf`) | `циклический<f32>` or `циклический<d64>` → a modular word takes an integer width |
| `saturatus<W>` | the same eight integer widths, the float widths `f16`, `bf16`, `f32` and `f64`, and `inf` (the same type as `inf`) | `saturatus<d64>` → a decimal takes only the trapping policy |
| `exactus<W>` | the eight integer widths, `d64`, the float widths `f16`, `bf16`, `f32` and `f64`, and `inf` | none: every width marker is valid; a float cell checks only where a non-finite value is stored or converted into it |

Bare `numerus` / `вещественное` remain shorthand for `i64` / `f64`.

Numeric width types expose compile-time members using
`Type.MEMBER`. For signed integer widths and `numerus` (en `int`), `MIN` is
`-2^(N-1)` and `MAX` is `2^(N-1)-1`. For unsigned integer widths, `MIN` is
zero and `MAX` is `2^N-1`. For `f16`, `bf16`, `f32`, `f64` and `вещественное`
(en `float`), `MAX` is the largest finite value, `MIN` the most negative finite
value, `INFINITY` and `NEG_INFINITY` the signed infinities, and `NAN` a
canonical quiet NaN. These members are constants, not float
classification tests. On numeric generic parameters (`знаковый I`, `беззнаковый U`,
`вещественное F`; en `signed I`, `unsigned U`, `float F`) the corresponding members
resolve for the concrete type at monomorphization. They are legal in constant
expressions, host code and kernel bodies. Target support may still refuse a
particular representation.

The bare marker (`i32`, `f32`, `d64`, `inf`) is the canonical spelling of a sized
numeric type. The wrapped spelling `numerus<W>` / `вещественное<W>` (en `int<W>` /
`float<W>`, and the same words of every locale pack) is **rejected** at parse
time with `numeric_wrapper_retired` (PARSE040), which names the form written and
the bare replacement. This covers family-correct forms (`numerus<i32>`),
wrong-family forms (`numerus<f32>`, `вещественное<i32>`), `numerus<d64>` and
`numerus<inf>`, the removed `numerus<d32>`, extra arguments, and the marker holes
`numerus<_>` / `вещественное<_>` (write bare `numerus` / `вещественное`, or a bare marker).
`inf` is the one marker with no range: it is integer-only (not a float width),
and an unbounded integer has no word to wrap or clamp at, so `циклический<inf>` and
`saturatus<inf>` are accepted and change nothing.

`d64` is the canonical **decimal** shorthand (`decimal[64, 8]` ≡ `decimal[8]` ≡ `d64`),
and parameterized fixed-point decimals are written `десятичное[W, S]` / `десятичное[S]` (en
`decimal[W, S]` / `decimal[S]`, where `decimal[S]` ≡ `decimal[64, S]`) for money,
accounting, and fixed-precision scaling. A `decimal[W, S]` value is a `W`-bit signed
two's-complement carrier scaled by 10⁻ˢ (`W ∈ 2..=64`, `S ≥ 0`, `10^S ≤ 2^(W-1) - 1`;
for example `decimal[2]` for 64-bit currency at scale 2, or `decimal[32, 2]` for a 32-bit
carrier at scale 2). Bare `десятичное` (en `decimal`) defaults to `d64` on the host, and
is refused in kernels and `<decimal D>` instantiations. A decimal literal in a decimal
context (`d64 a ← 4.2`) keeps its digit text, and `d64` is the scaled integer `i64` × 10⁻⁸: eight
fraction digits and a range of ±92,233,720,368.54775807, so `4.2 + 0.1` is
exactly `4.3`. Arithmetic is exact until the store, the same model as integers:
`+` and `-` are exact, `*` is exact and its scale grows (scale 8 × scale 8 is
exact at scale 16), and `/` rounds half-even to the larger operand scale. A
decimal intermediate has no carrier bound: it stays exact however large it
grows, and no operation traps except division by zero. **Shipped** on
clif-jit, Cranelift, Go, Python, TypeScript and Racket (`sexp`) for `d64` (and
on clif-jit, Cranelift, and the MIR interpreter for arbitrary `decimal[W, S]`;
other executable targets decline custom `decimal[W, S]` by name); Rust, C and
Swift still trap past a 128-bit carrier for `d64`, a defect, and device kernels keep that
bound. The decimal slot applies its policy where the value lands: it
rounds **half-even to scale `S`** and traps when the value leaves the `W`-bit signed carrier range, so
`amount * rate * (1 + tax)` rounds once, at the store; per-step rounding is
written as separate stores. Exact-width raw-bits bitcasts (`decimal[W, S] ↔ bW`,
e.g. `d64 ↔ b64` and `decimal[32, 2] ↔ b32`) are admitted on the signed carrier bits.
Decimals take only the trapping policy
(`saturating<d64>` and `wrapping<d64>` are rejected: a clamped money amount is
silently wrong). The `d` marker is integer-family only: `d64` is not a float
width. Integer literals in a decimal context are rejected
(`decimal_integer_literal_rejected`); write `1.0` or convert explicitly with
`↦`, as for every crossing between number families. A decimal literal with more
than `S` fraction digits into `decimal[W, S]` is a compile error: a written literal is
never silently changed, while a computed value is rounded by the slot. Display: with a `¶` spec the value prints exactly as the spec says (`12.5 ¶
".2"` is `12.50`, rounding half-even when the spec cuts digits); without one
(`print`, `§` holes) it prints the shortest form with trailing zeros dropped,
`12.5` and `12`, never `12.50` or `12.0`. A decimal stores its value only, with
no per-value scale.
`циклический<_>`, `saturatus<_>`, and `instans<_>` are marker holes:
the family stays identity and only the width/precision is inferred from a
same-family witness (exact marker, no lattice widening). Unsolved `_` is an
error, never the bare default. The wrapped holes `numerus<_>` and `вещественное<_>`
are retired with the wrapped numeric spelling (`numeric_wrapper_retired`). A
convert hint is never a type argument, so there is no hint hole; hints are
`через` clauses.

### Numeric model

The numeric rules below apply to
scalars on the host; tensors and kernels follow the same store rule
per element, with the device profile of ruling 18.

**Exact values, checked stores.** Integer arithmetic computes the exact
mathematical result; an expression is a number, not a container. For bounded
operands, exact intermediates are subject to the carrier range
[−2⁶³, 2⁶⁴ − 1] (the union of signed and unsigned 64-bit values). The exception
is a chain made only of `+`, `-`, `*`, `⇐`, `∧`, `∨`, `⊻` and `∼` that flows
directly into a `wrapping<W>` slot: the store takes the exact result modulo
2^W, and this chain does not trap at the carrier cap, no matter how large its
exact intermediate becomes. A backend may instead compute each step modulo
2^W, because the final bits are identical. The cap still applies wherever an
intermediate is read exactly — by `print` (including a `§` hole or `¶` format),
comparison, `/`, `%` or `⇒` — and where the result is stored into a
plain/trapping or saturating slot. Outside the wrapping-store exception, an
`inf` operand remains the opt-in way to do exact arithmetic beyond the cap
(see The unbounded integer `inf`). Every store applies its slot's policy:
declaration, assignment, `↑`/`↓`, field, argument, `верни`, `уступи`, collection
element, and the other store positions of the spec. `x * 3 / 2` with `x: u8 =
100` computes 150 and fits; with 200 it computes 300, which traps at a plain
store, not at the multiply. A check is omitted only where the compiler proves
the value fits. A value known at compile time is checked at compile time.

**Slot policies.** The policy lives in the type, read once at the declaration:

| Family | Policy at the store | Use |
| ------ | ------------------- | --- |
| bare marker `W` (default) | **traps** if the value does not fit | counts, sizes, money, indices |
| `циклический<W>` (en `wrapping<W>`) | **reduces** modulo 2^W | hashes, checksums |
| `saturatus<W>` (en `saturating<W>`) | **clamps** to W's bounds, once, at the store | pixels, audio, levels |

`saturating<u8>` with `x = 250` and `x + 200 - 100` stores 255, not the 155 that
clamping each step would give; per-step clamping is written as separate stores
into `saturating` slots. This departs from Rust `Saturating<T>` deliberately.
`циклический` reduces only at the store too (operator ruling 2026-10-02: math
happens in the ether): `(a + b) / 2` with `wrapping<u8>` 200 and 100 is
`300 / 2 = 150`, `a + b ≡ 44` is falsum and `print a + b` prints `300`. For
`+ - * ⇐ ∧ ∨ ⊻ ∼` that feed a store directly, reducing once at the end equals
reducing each step, so, for number types, a backend may keep per-operation
modular arithmetic there, where no one can observe the difference (raw bits
`b8`..`b64` are not numbers and act at their width); the operand of `⇒`, `/`, `%`
and a comparison is read, so it is exact. Ported hash and crypto code keeps its
results by storing into a `wrapping<W>` slot before dividing, shifting right or
comparing. A store into a narrower width applies the slot's policy
(`wrapping<u32>` into `wrapping<u8>` reduces). A value read from any cell is a
number; the destination's policy applies to the exact value whatever the source's
policy, without requiring `↦`. A constant stored with `←` follows the slot's policy
(`saturating<u8> w ← 300` is 255, `wrapping<u8> w ← -1` is 255, and a trapping
slot's certain trap is a compile error); a constant in an `=` position
(a `константа T X = e` constant at module level, in a block or as a `класс` member, field
default, enum member) must fit `W` whatever the policy; a construction field
written with `=` is the same fact. Under ruling 51 a compile-time-known value (a literal,
a named constant or an expression made only of those) is checked
at the store at compile time: a misfit into a trapping cell is a compile error and
a `циклический<W>` or `saturatus<W>` cell applies its policy.
The unbounded integer `inf` is a type (see its subsection below), so a
bounded expression still obeys the 64-bit range above and an `inf` slot never
applies a size policy.

The naming frame puts the policy outside and the representation inside:
en `trapping<W>`, `wrapping<W>`, `saturating<W>`; la `exactus<W>`, `циклический<W>`,
`saturatus<W>`. A bare marker takes its domain's default policy (`u8` is
`trapping<u8>`; integers and `d64` trap, floats follow IEEE).

**Shipped (N7a, N7e):** the trapping policy word (`exactus<W>` / en
`trapping<W>`, integer widths and `d64`), bare markers in every type position,
and signed widths on `циклический<W>` — `wrapping<i8>` reduces into the signed
range, so `100 + 100` stored into it is −56. **Shipped (float cells,
2026-10-01):** `saturating<F>` and `trapping<F>` (la `saturatus<F>`,
`exactus<F>`) over `f16`, `bf16`, `f32` and `f64`, each its own type. A float
cell follows its container: the policy applies where a value lands in the cell,
never inside an expression, and no operation traps. Bare float follows IEEE:
overflow gives ±infinity, NaN propagates. `saturating<F>` is
`saturating<F, min_finite … max_finite>`: overflow and ±infinity clamp at the
store, NaN traps. `trapping<F>` traps on any non-finite store or conversion.
`циклический<F>` (en `wrapping<F>`) is still rejected: a modular word takes an
integer width. The trapping float cell is not available on device targets.

**Ranged store policies.** A store policy takes a range as a
second argument after the width: `saturatus<u32, 0 ‥ 8>` (en
`saturating<u32, 0 ‥ 8>`) stores into `u32` and clamps into `[0, 8)`;
`exactus<i32, -2 ‥ 3>` (en `trapping<i32, -2 ‥ 3>`) traps outside `[-2, 3)`;
`циклический<u32, 0 ‥ 8>` (en `wrapping<u32, 0 ‥ 8>`) reduces modulo the range's
length, offset by its low end, so `10` stored in `wrapping<u32, 0 ‥ 8>` is `2`.
The range is its own type-argument slot (`range_argument`), told apart from a
type or a `size` argument by the range glyph after its first bound. Canonical
formatting pads `‥` and `…` with spaces on both sides in type positions; the
parser continues to accept the earlier tight spelling.

- **The width stays explicit.** The representation, the ABI and the kernel index
  envelope are the width's; the range refines inside it, and a literal range must
  fit it while a run-time size end is intersected with it at the store. Both
  ends are always written (`0 …` alone is `PARSE040 range_bound_required`).
  `‥` is half-open (`0 ‥ 8` holds `0` through `7`) and `…` is inclusive (`0 … 7`).
  `∞` and `-∞` mean no bound on that side (`saturating<i32, -∞ ‥ 8>`); `∞` stays
  illegal as an integer value. `int` (la `numerus`) is admitted as a range width
  for ranged policy types only (`trapping<int, 0 ‥ E>`, `wrapping<int, 0 ‥ E>`,
  `saturating<int, 0 ‥ E>`), and host `при` coordinate binders over tensor and
  matrix axes with definite extents are typed as `trapping<int, 0 ‥ E>`. Unsigned
  widths need a low end of at least 0;
  signed widths take negative ends (`-2 ‥ 3`). A literal range the width cannot hold,
  a literal empty range, or a float, decimal or `inf` width are named `SEM008` refusals. A named
  range end may take one `+ NATURAL` or `- NATURAL` offset, optionally following
  `size` (`A + 2`, `size B - 1`); arbitrary expressions are not bounds. A named
  end resolves to a static size (`const size N = 8`) at module or block scope, or
  remains a run-time size witness whose stores intersect the range with the width;
  a value name or an unbound size stays `ranged_policy_bound_not_constant`.
- **The policy word is mandatory.** `u8<0 ‥ 8>` is
  `SEM008 ranged_policy_word_required`; the edge behaviour is always visible.
- **Each existing form is sugar for one explicit form.** `saturating<u8>` is
  `saturating<u8, 0 … 255>`, a bare `u8` is `trapping<u8, 0 … 255>` and `inf` is
  `trapping<inf, -∞ … ∞>`. A range that is the whole width is the plain form:
  the two spellings are one type, and no existing program changes.
- **Arithmetic stays unbounded; the store applies the range.** A value read from
  a ranged cell computes as its width, so `cx + 1` is exact and
  `saturating<u32, 0 ‥ 8>` mixes with any other `saturating<u32, ..>` value in
  arithmetic. Only a store into a ranged cell (declaration, assignment, argument,
  return, field, element, `↑` `↓`) applies the policy once; storing a value of
  another range is a store. A constant stored with `←` follows the policy, and a
  trapping cell's certain trap is a compile error. A value of any integer policy
  stores into a ranged cell and the destination range applies; `↦` is not needed,
  though it stays legal. An empty witness intersection can fail at a store, exactly
  as for the unranged words; `↦` into a `trapping` ranged cell is a checked
  narrowing and is failable.
- **Where it is built.** The MIR runner and the Rust target apply a range;
  the Faber source emitter keeps the authored form (`фабер format` prints a
  range half-open); every other target and every kernel refuse the type by name
  (`SEM010 ranged_policy_target_unsupported`, `SEM008 nucleum_ranged_policy_not_built`).
  On the host, a ranged index proves its access when `0 ‥ E` contains its
  range, and otherwise is refused by name (`E1168 index_range_not_contained`);
  witness ends are compared by identity. Float ranges and kernel facts remain
  later parts of the series.

**List size ranges.** A bracketed length range is the second argument of `lista`:
`lista<numerus, [4 ‥ 8]>` (en `list<int, [4 ‥ 8]>`) holds four to seven
elements and `lista<numerus, [1 … ∞]>` is never empty (transitional `lista<T, размер lo ‥ hi>` remains accepted and re-emits in `[...]`). The brackets mark a
count bound: a bare range bounds a value (`exactus<u8, 0 … 255>`), and
`lista<T, 4>` or `lista<T, 4 ‥ 8>` is retired by name
(`SEM008 list_count_needs_size`). A list range is
trapping only and takes no policy word: `saturatus<lista<T>, …>` and the other
policy words around a list are `SEM008 ranged_list_policy_word`. `lista<T>` is
`[0 … ∞]` and `lista<T, [N]>` is `[0 … N]`, one type each. A push past the maximum and a
removal below the minimum report on `⇥`, a `↦` into a range checks the length
and takes `⊥`, and `primus` / `ultimus` of a range with a floor of one return
`T`. Both ends are integer literals or `∞` (`ranged_list_bound_not_constant`),
non-negative (`ranged_list_bound_negative`) and the range holds a length
(`ranged_list_range_empty`); a literal outside it is
`SEM011 ranged_list_length_out_of_range`; a target that does not lower it is
`SEM010 ranged_list_target_unsupported`.
**Shipped (N7c/N7d):** the
retirement of the long forms: the canonical emitter writes the bare marker and
the parser rejects `numerus<W>`/`вещественное<W>` (en `int<W>`/`float<W>`) with
`numeric_wrapper_retired`; the policy words keep their `<W>`.

**Implicit and explicit failure differ.** A failed implicit store is a trap of
its own identity: it never enters the `⇥` channel, even inside `делай … поймай`,
and its message names the value, the destination type and the slot (for an
inferred slot, the expression the type came from). Only an explicit `↦` is
recoverable (`⇥`, `⊥`, `перехвати`). `⊥` never catches a trap.

**Expression types: the range rule.** The type of a trapping integer
expression is the smallest integer type that holds every possible result,
computed by interval arithmetic from the operands' declared types and never
from the destination. With `u8` operands `a + b` and `a * b` are `u16`, `a - b`,
`-a` and `∼ a` are `i16`, and `a / b`, `a % b`, `a ⇒ n`, `a ∧ b` and `a ∨ b` are
`u8`. Only trapping types grow. A `циклический<W>` or `saturatus<W>`
operand takes part by its declared width and gives the same range-rule type: the
word reduces or clamps only where a value is stored into a slot, never
mid-expression (number types only: raw bits `b8`..`b64` act at their width).
Growth stops at the 64-bit containers: past them the
type keeps the sign of the range (`i64` if it can be negative, else `u64`), so
`u64 - u64` is `i64` (operator ruling 2026-09-30: it does not become `inf`;
write `a ↦ inf - b` for the exact difference). `_` slots take the expression's
type (`константа _ t ← a + b` with `u8` operands is `u16`); a collection literal
with no declared element type, conditionals and `сумма` follow
the same rule. The one exception to the growth cap is an operand typed `inf`:
see The unbounded integer `inf`.

**Untyped constants.** A literal, or an expression made only of literals, is
an exact number with no type. Beside a typed operand its value joins that
operand's range; in an annotated slot it takes the slot's type and must fit at
compile time (`константа u8 d ← 10 - 100` is a compile error); otherwise it
defaults to `int`. A constant of any length is an
exact number: an integer literal has no upper bound (see The unbounded integer
`inf`), and where it may land is decided by the slot. Beside a float operand it is checked once: an integer
constant must be exactly representable (`x + 1` with `x: f64` is legal, 2⁵³ + 1
is a compile error), a constant beyond the float's finite range is a compile
error, and a decimal literal rounds to the nearest float.

**Implicit widening is lossless only.** Integer widenings that hold every value
stay implicit (`u8 → i16`); `u64` has no bounded target and requires `↦`, and
its one implicit target is `inf` (every integer width widens into `inf`, which
widens into nothing). Crossing number
families (integer, `d64`, float) always needs `↦`, in arithmetic and at stores:
`константа вещественное f ← n` with `n: i32` needs `n ↦ f64`. `u64` with a typed signed
operand is a compile error in every join (arithmetic, value conditional branches, `∧ ∨ ⊻`,
collection literals, `сумма`): `u64_signed_arithmetic_requires_conversion`,
fixed with `↦` (to `i64` or to `inf`). Untyped constants are exempt (`x - 1` with `x: u64` is fine).
Kernels widen integers the same way, and refuse an implicit join that would yield
`f64` (write `x ↦ f64`).

**Division.** `/` is the programmer's division and `÷` the mathematician's. On
integers `a / b` is ⌊a / b⌋ and `a % b` is `a − b·⌊a / b⌋`, which takes the
**divisor's** sign: `7 / 2` is 3, `-7 / 2` is −4, `-7 % 2` is 1, `7 % -2` is
−1. The only failure is a zero divisor. Floor is the mathematical division
(`x % 2 ≡ 1` holds for every odd `x`, and `/` agrees with `⇒`); code ported from
C, Java, Rust or Go changes its results on negative operands. `/` on floats is
IEEE division. An operation's type is fixed by its operands, never by the
destination: `константа вещественное avg ← a / b` with integer operands is a compile
error (`integer_quotient_to_float_requires_true_division`) whose help points at
`÷`.

`a ÷ b` is real division and never yields an integer, including between
constants. On floats and `d64` it equals `/`. On integers the result is the
smallest float that represents every value of both operand types exactly,
never below `f32`:

| Widest integer operand | `÷` result |
| ---------------------- | ---------- |
| `i8`, `u8`, `i16`, `u16` | `f32` |
| `i32`, `u32`, `i64`, `u64`, default `int` | `f64` |

Mixed widths use the wider operand (`i8 ÷ i32` is `f64`). Operand types are the
range-rule types (`(a + b) ÷ c` with `u8` operands keys on `u16`); an untyped
constant joins by value (`u8 ÷ 2` is `f32`) or defaults to `int` alone (`7 ÷ 2`
is `f64`, 3.5). `f16` is never chosen implicitly. `÷` has `/`'s precedence and
associativity and the same glyph in every locale. It is not exact: `1 ÷ 3`
rounds, and `i64`/`u64` values above 2⁵³ round even in `f64`. An integer zero
divisor traps; float operands keep IEEE (`x ÷ 0.0` is ∞). It has no method
twin. The same result type applies per element on tensors.

**Bit operations and shifts are pure math.** `∧ ∨ ⊻ ∼` and unary `-` compute the
exact value on infinite two's-complement integers, so `∼ x` is `-x - 1` (`∼ 250`
is −251, which traps when stored into an unsigned slot; `flags ∧ ∼ mask` still
works). Fixed-width complement is what `wrapping<W>` is for (`∼ x` on
`wrapping<u8>` 250, stored into a `wrapping<u8>` slot, is 5). `x ⇐ n` is `x * 2ⁿ` and `x ⇒ n` is `⌊x / 2ⁿ⌋`. The
count is not masked to a receiver width: `x ⇒ n` past the value's size is 0 (or
−1 for a negative `x`) and never traps, `x ⇐ n` traps only past the 64-bit
range (never on an `inf` operand), on `wrapping<W>` it wraps at the store, and a
negative count is an error (a compile error for a constant). The count may be
any integer type.

**Comparisons are exact across families.** `≺ ≻ ≼ ≽ ≅ ≇` accept operands from
different number families with no `↦` and compare the true mathematical values
(`i64 ≺ f64` is exact even above 2⁵³; NaN compares false). `≈`/`≉` compute in
the float operand's width. `≡`/`≢` are structural and exact-type except for integer values, so
`1 ≡ 1.0` is rejected. For same-typed classes (`класс`) and unions
(`объединение`), structural equality compares every field recursively; union
values must also have the same variant. The rule requires every field and
payload to support `≡`, and a non-comparable field is refused with a diagnostic
naming it (refusal is partial). Between integers of any width and policy `≡`/`≢` compare by exact value, as `≺` does;
across number families they are unchanged. A comparison stores nothing, so the family-crossing rule
does not reach it.

**Whole-aggregate square comparisons.** The universal all-element square comparison
glyphs `⊏` (`U+228F`), `⊑` (`U+2291`), `⊐` (`U+2290`), and `⊒` (`U+2292`) sit at the
comparison tier alongside `≺ ≻ ≼ ≽ ∈ ∉` and are backed 1-for-1 by the zero-underscore
methods `below`, `beloweq`, `above`, and `aboveeq` on numeric `tensor`, `vector`, and
`matrix`. Each tests whether every coordinate satisfies `<`, `<=`, `>`, or `>=`
(universal all-strict quantification, not Pareto product order) and returns a single
scalar `bool` through a fused boolean reduction without allocating an intermediate
mask buffer. In particular, tied coordinates and empty shapes follow universal
quantification rather than strict partial-order laws: for `a = [1, 2]` and `b = [1, 3]`,
`a ⊑ b` is `true` and `a ≢ b`, yet `a ⊏ b` is `false` (coordinate 0 ties); for any
empty shape `[0]`, all four operators—including `empty ⊏ empty`—evaluate vacuously to
`true`. Operands are either two equal-shape aggregates from the same family with
matching numeric element type, or one numeric shaped aggregate and a matching scalar
(both broadcast directions for glyphs; same-shape or scalar argument for methods). Any
floating-point `NaN` yields `false`.
Non-shaped operands (sets, ranges, lists, strings, scalar pairs), cross-family
pairs, non-numeric elements, shape mismatches, and element-type mismatches are
rejected with structured diagnostics.

**Conversion.** `↦` is the checked, recoverable form (`∷` states only
what the compiler can prove, and `↦` is a check). Into a trapping integer type
it is a magnitude-checked narrowing that fails through `⇥`, `⊥` or `перехвати`. Into
a `wrapping<W>` type it reduces the exact source value modulo 2^W, and into a
`saturating<W>` type it clamps it; neither can fail and neither takes a `⊥`
(integer and `d64` sources). `вещественное ↦` an integer width `W` saturates at the target
width, NaN converting to `0` (the cross-tier Rust `as` status quo); integer
`W` arithmetic traps on overflow while float→integer conversion
clamps. Overflow policy lives in the type. For number types there are no per-operation
checked, wrapping, or saturating method families (raw bits `b8`..`b64` act at
their width). To ask "does this fit?" of untrusted
input, convert it to the narrow type with `↦` and handle the failure through the
error channel. The `inf` rows are in The unbounded integer `inf`.

**AIR.** AIR (`@ радикс lane "air"`) has no representation for a trap, so in an
AIR-lane function an integer store is admitted only when the range rule proves
it fits, and an operation whose exact intermediate could leave the 64-bit range
is rejected the same way. A store that would need a runtime check is a compile
error naming the store; declare a wider slot, or write `↦` with a `⊥` default.
There is no exemption. An `inf` type is rejected in an AIR-lane function
outright (`air_unbounded_integer`): AIR has no representation for a heap value.

**The unbounded integer `inf`.** `inf` is the opt-in integer with no range: every integer is a
value, ∞ and NaN are not (`inf` has no upper bound; ∞ is not one of its
values). It is never a default and is never inferred from bounded operands; an
author writes `inf` in a slot or converts with `↦ inf`. Its rules in full:

- **Spelling.** `inf` is a width marker in the `numerus` family, written the
  same in every locale: it is not a keyword and has no glossary word, and, like
  `u8`, it is reserved in type position only. `inf`, `trapping<inf>`,
  `wrapping<inf>` and `saturating<inf>` (la `exactus<inf>`, `циклический<inf>`,
  `saturatus<inf>`) are one type; the policy words are accepted and never
  produce a wrapping or saturating word. `фабер format` keeps the author's
  spelling among them. `∞` remains the IEEE float literal and is never an `inf`
  value (`константа inf x ← ∞` is a compile error); a float ∞ prints as `inf`, the
  same three letters, by the long-standing float print rule.
- **Literals.** An integer literal may have any number of digits in decimal,
  `0x`, `0o` and `0b` forms. A literal, or an expression made only of literals,
  is an exact untyped constant whatever its size, folded exactly. It lands
  where its exact value fits: in an `inf` slot, or beside an `inf` operand,
  always; in a bounded slot, beside a bounded operand, or as the default `int`,
  only if it fits that range, else `numerus_literal_out_of_range` (so
  `константа _ x ← 18446744073709551616` is a compile error and
  `константа inf x ← 18446744073709551616` is legal). A `случай` constant pattern on
  an `inf` subject takes a big literal. A position that names a size or a
  code rather than a value (capacity, tensor extent, `выход` code, `тест`
  count, enum member value) keeps the `u64` range: a longer literal there is a
  parse error.
- **Join.** An operand typed `inf` makes the result `inf` for every integer
  operator (`+ - * / % ⇐ ⇒ ∧ ∨ ⊻`, unary `-` `∼` `√ ∛ ∜`, `power`, `сумма`, value conditional
  branches, collection literals). An untyped constant beside an `inf` operand
  joins by exact value. Nothing else changes: bounded operands keep the 64-bit
  cap, and `u64 - u64` stays `i64` (it does not become `inf`).
- **Widening.** Every integer width, `u64` included, widens implicitly into
  `inf` (`константа inf x ← u` needs no `↦`); `inf` widens into nothing. Crossing
  families (float, `d64`) still needs `↦`.
- **Arithmetic.** Exact and never a size trap: `+ - *` do not trap; `/` is
  floor and `%` the floor remainder; `∧ ∨ ⊻ ∼` act on infinite two's
  complement; `x ⇐ n` is `x · 2ⁿ` and `x ⇒ n` is `⌊x / 2ⁿ⌋` with no cap;
  `power` is exact; `÷` is true division in `f64`. The only failures are a
  zero divisor, a negative shift count or exponent (the existing traps), and
  exhaustion of memory, which is a resource fault: fatal, never the `⇥` channel,
  never caught by `поймай`. The language sets no upper bound; an implementation
  may (the MIR runner has a configurable bit-length ceiling).
- **Comparison and keys.** `≺ ≻ ≼ ≽ ≅ ≇` compare exact mathematical values
  against any integer width, `d64` or float (±∞ order beyond every integer);
  `≡ ≢` compare integer values exactly across widths and policies, including `inf ≡ i64`. An `inf` value is hashable
  and totally ordered, so it is a valid `tabula` key and `copia` element.
- **Stores.** A store into an `inf` slot is total and emits no check. A store
  from an `inf` value into a bounded trapping slot is an implicit checked
  narrowing: it traps (`implicit_store_out_of_range`, never `⇥`), unless a
  constant is proven to fit. A `wrapping<W>` or `saturating<W>` slot reduces or
  clamps an `inf` value without requiring `↦`; `↦` stays legal.
  `saturating<u64> hi; hi ↑` at the bound still
  traps; the clamp is written `((hi ↦ inf) + 1) ↦ saturating<u64>`.
- **Conversion `↦`.** Any bounded integer, including a word, converts to `inf`
  and never fails. `inf ↦` a trapping width is a magnitude-checked narrowing and
  is failable (a handler is required except for a proven constant); into
  `wrapping<W>` / `saturating<W>` it reduces / clamps and cannot fail. `inf ↦`
  a float rounds to nearest-even and yields ±∞ beyond the float's finite range
  (a constant beyond it is a compile error); a float or `d64` `↦ inf` needs a
  rounding choice, `через floor|ceil|half_even|trunc` (toward −∞, toward +∞,
  nearest with ties to the even neighbour, toward zero); the bare conversion is
  `SEM016 float_to_integer_requires_rounding`. The conversion is failable and
  reports on the error channel for NaN and ±∞ (a handler or `⊥ default` applies,
  as for other failable numeric conversions). `inf ↦ d64` is range-checked and
  failable. `textus`/`ascii ↦ inf` accepts an
  optional sign and digits of any length (failable on malformed input; `через
  hex|bin|oct` as for other integers); `inf ↦ textus` writes the decimal digits.
  `inf ↔ lista<b8> через be|le` is the minimal two's-complement encoding and its
  exact inverse. `inf ↦ bN` is rejected (no fixed width), and
  `inf ↦ littera через code` is not a row (write `x ↦ u32 ↦ littera через code`).
  `inf ↔ valor`/`json` carries the integer exactly.
- **Host only.** `inf` has no device layout. `tensor`, `sparsa`, `vector` and
  `matrix` reject an `inf` element (`tensor_element_unbounded`; use
  `lista<inf>`), a kernel rejects an `inf` parameter, return, local or field
  (`nucleum_host_type`), and an AIR-lane function rejects every `inf` type
  (`air_unbounded_integer`).
- **Collections and loops.** `lista<inf>`, `tabula<inf, V>`, `copia<inf>`,
  tuples, `inf ∪ nihil`, genus fields, variant payloads and generic
  instantiation at `inf` are ordinary. In `для диапазон a ‥ b` the binder takes the
  join of the bounds (an `inf` bound gives an `inf` binder).
- **Display.** `print`, a `§` hole in a template and a composite print show the
  decimal digits with a leading `-` for a negative, with no grouping or suffix;
  the `¶` integer specs apply as for `int`.

**What is shipped.** `inf` is shipped; every rule above is checked at compile
time and computed exactly at run time. The front end accepts the type in all
four spellings, the host-only rejections, big literals and their slot rule, the
join, widening, store and conversion typing rules, and comparisons. Literal-only
float expressions fold exactly before the slot rounds them. Run-time
semantics are carried per target, on an unbounded integer of the target's own:

- **Supported.** The MIR runner (the oracle), Rust, TypeScript, Go and Python
  run the arithmetic, comparison, conversion and display rules above; the
  runner also runs the `для` binder over `inf` bounds. The runner, Rust and TypeScript also carry
  the `lista<b8> через be|le` and `valor`/`json` rows with every digit; Go carries
  `valor ↦ inf` and `lista<b8> через be|le`. The Racket (`sexp`) target carries the
  arithmetic and comparison rows.
- **Named gaps.** Python has no `↦ valor` and no `lista<b8>` route; the Racket
  target lacks formatted display, genus printing and `↦ valor` (as it does for
  every type); Go fails closed on a few container and intrinsic constructs
  holding an `inf`. Swift uses `FaberRuntime.Magnus` for arithmetic, comparison,
  conversion, text, byte, `valor`, display, list-index and `для` range rows;
  other forms produce a named `inf_target_unsupported` diagnostic.
  TypeScript uses `number` through ±(2⁵³−1), then promotes
  `int`, `i64`/`u64`, and 64-bit modular or saturating integer cells to exact
  `bigint` values; narrower integer widths remain `number`. Values are
  normalized to `number` at number-only JavaScript APIs, and integer/float
  comparisons retain exact ordering. Each remaining gap is a named compile-time
  diagnostic or a documented trap, never a bounded substitute.
- **Fail closed.** LLVM and Wasm have no unbounded carrier and reject `inf`
  with a named diagnostic (`llvm_target_inf_unsupported`,
  `mir_wasm_unsupported`). The language does not change to fit them. Metal,
  WGSL and AIR never carry `inf`: it is host only, rejected by language rule
  before emission.

The per-target rows with their open gaps are kept in the target capability
matrix and the numeric model; this file states only the language.

### Generic Collections

| Faber          | Meaning  |
| -------------- | -------- |
| `lista<T>`     | array    |
| `lista<T, [N]>`  | shipped bounded array (en `list<T, [N]>`); capacity uses `[N]` (or `[lo … hi]` / `[lo ‥ hi]` for length ranges, `[_]` to infer capacity); transitional `lista<T, размер N>` remains accepted; bare `lista<T, N>` is `SEM008 list_count_needs_size`. |
| `queue<T>`     | shipped; unbounded FIFO queue |
| `queue<T, [N]>`  | shipped bounded FIFO queue; capacity uses `[N]` (`[_]` infers capacity); transitional `queue<T, размер N>` remains accepted. |
| `stack<T>`     | shipped; unbounded LIFO stack |
| `stack<T, [N]>`  | shipped bounded LIFO stack; capacity uses `[N]` (`[_]` infers capacity); transitional `stack<T, размер N>` remains accepted. |
| `tabula<K,V>`  | map      |
| `tabulae<K,V>` | ledger: a map that keeps its entries in insertion order (en `ledger`); `tabula` and `tabulae` sit one letter apart on purpose, "two shades of the same thing" (Roman account books were `tabulae`). Parses and type-checks in every type slot a map is accepted; every operation on a ledger value is refused (`ledger_operation_not_implemented`) until the operations land. |
| `copia<T>`     | set      |
| `promissum<T>` | promise  |
| `cursor<T>`    | iterator |
| `tensor<T, Figura>` | dense homogeneous buffer whose shape `Figura` is part of the type: element type and rank are static; each extent is a compile-time size or an explicitly lifted run-time size (`size n`), checked at its store; numeric methods require numeric element types |
| `vector<T, [N]>` | register-class numeric vector with static width `N` (single dimension, not buffer-backed). Canonical spelling uses `[N]` (matching `vf32[4]`, `tensor<T, [...]>`, and `matrix<T, [R, C]>`); `vector<T, [_]>` is the width hole. Transitional `vector<T, размер N>` / `vector<T, размер _>` remains accepted and re-emits as `[N]` / `[_]`; bare `vector<T, 4>` is `SEM008 vector_width_needs_size`, and bare `_` is `SEM008 capacity_hole_requires_size`. |
| `matrix<T, [R, C]>` | register-class numeric matrix with exactly two static dimensions (not buffer-backed and not a tensor alias) |
| `atomic<T>` | storage-sensitive atomic cell; v1 accepts `i32` / `u32` elements only and access must go through atomic methods |
| `sparsa<T, Figura>` | sparse homogeneous buffer whose shape `Figura` is part of the type (element type, rank, and extents are compile-time); omitted coordinates equal zero; numeric methods require numeric element types |
| `trapped<R, T>` | built-in discriminated union of a `перехвати` capture boundary: `returned` carries `value: R`, the block's trailing expression, and `thrown` carries `error: T`, the error type or union of error types that can escape; `R` and `T` are separate slots, so a `string` success with a `string` error is legal; read it with an ordinary `сопоставь` (en `match`) |
| `erratum<T>` | en `error<T>`; the compiler-owned error carrier: one field `payload: T` and nothing else (no message, origin or cause). It is what `⇥ T` means underneath and what `поймай` binds around; a nested `⇥ erratum<T>` is mechanical expansion. Reader spellings come from the locale packs (`error` in en, `erratum` in la). |

`size` is an exact natural value type (including zero); `int` may be negative. Lift an `int` at its checked store: `let size N ← n` (la `sit magnitudo N ← n`) captures a write-once run-time size witness for tensor extents and literals. It requires an initializer; `mut size`, `ref size`, and deferred `let size N` are not witnesses. A static size is `const size N = 64` (la `fixum magnitudo N = 64`), with a natural literal. The retired `const size N ← n` reports `PARSE010 runtime_const_retired`, with `let size` as replacement. The store checks `n ≥ 0` once; failure is a recoverable error. Signatures cannot bind `int` parameters remotely, and a bare value name is never a lift. A size value widens to read-only `int` (`print N`, `N + 1`).

A `figura` is `_`, a natural number, a size identifier, or a bracketed list of nested figura values; empty `[]` is rank-0. Dimension arithmetic admits addition or subtraction of natural constants and division by positive natural constants: `[N-1]`, `[D/2]`, and `[(D-2)/3]`. Division binds more tightly than addition or subtraction. Size division is exact, so a negative extent, zero divisor, or nonintegral result is invalid; it does not use ordinary integer floor division. Bare `tensor<T>` is incomplete — use `tensor<T, []>` for rank-0 or `tensor<T, _>` to infer shape.

Shape lists can contain `_`, as in `row.expanded([_, 64])`. These holes are valid only in tensor shape arguments. A shape witness or expected tensor type supplies their extents; they are not scalar placeholders.

`a.dot4(b)` sign- or zero-extends each lane before multiplying, then sums into `i32`. Both vectors must have four `i8` or `u8` lanes (mixed signedness is allowed); otherwise `E1836`.

`vacua` is the default empty instance of the declared type on the left, whatever that type is. A list, map, or set gets the empty collection. A dense `tensor<T, Figura>`, `vector<T, [N]>`, or `matrix<T, [R, C]>` gets its zero, so `tf32[2, 3] blank ← vacua` means exactly `tf32[2, 3] blank ← tf32[2, 3] {}`: the shape is the declared shape and every element is zero. That holds wherever the type is known (a declaration, an assignment target, a parameter, a return). Every extent must be resolved, as for the typed zero: a `_` extent, a non-literal vector width or matrix extent, or an affine extent (`[N+1]`) leaves nothing to build and is refused with `SEM011 vacua_requires_resolved_extents`. `vacua` for `tensor<T, []>` produces a rank-0 tensor (one default-initialized element slot, its zero). `vacua` for `sparsa<T, Figura>` (any shape) produces an all-zero sparse tensor with no stored entries.
`matrix<T, Figura>` requires exactly two dimensions; bare `matrix<T>` and one- or three-axis matrix shapes are rejected.
`atomic<T>` requires `T` to be `i32` or `u32` in v1. Atomic cells are not interchangeable with their element type; use `load`, `store`, `exchange`, and `compare_exchange` receiver methods.
Construct multi-dimensional tensors via `structa` / `↦`, or build the typed zero with `Type {}` (below).

**The typed zero `Type {}`.** The zero of a type is written as the type followed by empty braces; it is the `typed_constructor` rule (`Genus { field ← value }`) applied to every type: `{}` means build a value and override nothing, so every part takes its default. It is legal for `tensor<T, Figura>`, `vector<T, [N]>`, `matrix<T, [R, C]>` and their prefixed sugar (`tf32[2, 3] {}`, `vf32[4] {}`, `mf32[2, 2] {}`), including a tensor whose element is a vector (`tensor<vector<f32, [4]>, [H, W]> {}`) and extents that are size parameters; a vector width and a matrix extent must be literals (`constructor_register_extent_requires_literal`). It is a value expression, so it can be a receiver (`tf32[4] {}.reple(1.5)`). Where the type is already declared, `vacua` is sugar for it: `T x ← vacua` and `T x ← T {}` are the same value for a tensor, vector, or matrix `T`. The bare type as a value (`← tf32[2, 3]`) is retired and refused with `PARSE030 constructor_requires_empty_braces`; `Type []` is refused by the same diagnostic; `lista<…> {}` is refused by name (`constructor_type_not_claimed`); a call-form constructor is refused (`constructor_store_position_only`). The stated bracket constructor `lista<T>[1, 2]` builds a list whose element type is `T` and may leave a type-argument slot as a hole its elements solve (`lista<_>[1, 2]` infers the element, `кортеж<_, string>[1, "x"]` the first tuple slot); a slot the elements cannot solve is a named error (`cannot_infer_empty_list_element_type` for `lista<_>[]`, `expression_type_mismatch` for `кортеж<_, string>[1, 2]`). Like every constructor it is a store-position form, so `f(lista<int>[1, 2])` is `constructor_store_position_only` and the value must be bound to a name first, while `lista<…> {}` stays refused by name. A bracket literal is the same constructor with the type left out: the bare `[1, 2]` is a hole with a default, so in a typed cell it takes the cell's bracket type — `const lista<int> xs ← [1, 2]`, `const copia<int> s ← [1, 2]` (en `set<int>`) and `const кортеж<int, int> t ← [1, 2]` build the list, the set and the tuple the cell declares; a set collapses its duplicates, and `_ [1, 2]` is the hole with no default that must be solved from context (`const copia<int> s ← _ [1, 2]`). There is no fill form: data enters a typed value by conversion (`↦`), never by the constructor. **The inferred constructor `_ { … }`.** With the hole type `_` before the braces the constructor builds the expected type, so the type is not written; it takes fields (`_ { name ← value }`), entries (`_ { "key": value }`, the `json_literal` members) or the empty `{}`, and without an expected type it is `SEM016 inferred_constructor_no_expected_type`. The braces alone carry the same meaning: `{ field ← value }` leaves the type slot out, which implies the hole, and the cell supplies the type; the bare form claims as a constructor when its head member is a field initializer (`←`, `↤`, or the temporarily accepted legacy `=`), while `{"key": value}` stays a JSON literal. An empty `{}` or `[]` has no contents to borrow a default from and needs a typed cell (`const copia<int> s ← []`, `const lista<int> xs ← []`, `const json j ← {}`); with no typed cell it is `SEM016 inferred_constructor_no_expected_type`, and `vacua` (en `empty`) is the contents-free spelling of the same empty value wherever the type is declared. A stated type before a keyed literal builds that type (`json { … }`, `map<K, V> { … }`), a bare keyed literal needs a typed cell. `*` is the field-list hole, legal only as the sole argument of `record<...>` (la `ratio<...>`): `record<*>` is the whole field list, solved from the shape, `record<g: f32, *>` is `ratio_field_list_hole_not_sole`, and `record<_>` stays `ratio_type_arg_label_required`; a bare `{ field ← value }` with no typed cell is `record<*>` (a record), while `_ { … }` has no default.
`Type(...)` is not a construction form: `vector<f32, [4]>(...)`, `matrix<f32, [2, 2]>(...)`, `tensor<f32, [2, 2]>(...)`, and scalar forms such as `numerus("42")` are rejected. Use `value ↦ Type`, named library constructors, or `Genus { field ← value }` records.

Tensor index/shape intrinsic slots (`accipe`, `ponde`, `reshape`, `crea`, `structa`) accept integer lists that fit the canonical `lista<numerus>` / `&[i64]` runtime boundary at call sites (e.g. `lista<u32>` for GPU thread ids; not `lista<u64>`). This is a structural exception scoped to those slots — it does not widen the signed↔unsigned numeric lattice (see Index vector parameter policy in `tensor-intrinsics.md`).

A tensor's `formata<tf32[1, D]>()` (en `view`) takes a tensor type, also writable as `formata<tensor<f32, [1, D]>>()`, and preserves its element type and count. For symbolic axes, the host checker currently accepts identical nonzero normalized products of literals and size parameters with an `i64`-representable literal coefficient, such as `[D]` and `[1, D]`; it folds literals, drops factors of one, and compares parameter factors regardless of order. A dominating product-equality fact over immutable size parameters also proves a split count: `утверди H * DH ≡ QD` (en `assert`) lets a `tf32[H, DH]` receiver reshape to `tf32[QD]`, and a `если` guard proves the same way — `если H * DH ≡ QD` on its taken edge, `если H * DH ≢ QD` on the untaken (`иначе`) edge. The fact equates exactly the two written size-parameter products: a literal factor, a computed operand, or an equality naming other parameters proves nothing, and the fact ends with its assertion frame or branch, so outside the block that established it the count is unproven again. An unproven symbolic count is `SEM011:tensor_formata_unproven_symbolic_reshape`. The receiver form `formata<_>()` takes its target tensor type from the expected type; without an expected tensor type it reports `SEM011:tensor_formata_hole_requires_expected_type`. The Rust emitter still refuses symbolic targets.

Value unions use inline `T ∪ U` (nullable: `T ∪ nihil`). The standalone `∪` hole infers a multi-member union; `_` infers a single inhabitant. Tagged unions use `объединение`.
`copia.unio()` is a set method, not a type constructor.

### Type Sugar

The bare width marker (`u32`, `f32`, `d64`, `inf`) is the canonical spelling of a
sized numeric type, and `lista<u32>` is the canonical collection form. The wrapped
`numerus<W>` / `вещественное<W>` form is rejected (`numeric_wrapper_retired`). Type
sugar (`lu32`, `tf32`, …) is an ergonomic alternate spelling for collection
types. It is **type-position only** and **semantically identical** to the long
form — the compiler treats both the same. This is the single canonical
reference for sugar; the rest of the specification uses the long collection form.

Sugar combines a width marker with an optional one-letter family prefix. Width
markers are `i8`/`i16`/`i32`/`i64` (signed), `u8`/`u16`/`u32`/`u64` (unsigned),
and `f16`/`f32`/`f64` (float); `inf` (the unbounded integer) is a bare marker
only. A bare width marker (no prefix) sugars the scalar
numeric type; a family prefix sugars a collection of that width. In the grammar,
`WIDTH_MARKER` is a bare marker; `LISTA_WIDTH_SUGAR`, `TENSOR_WIDTH_SUGAR`,
`SPARSA_WIDTH_SUGAR`, `VECTOR_WIDTH_SUGAR`, and `MATRIX_WIDTH_SUGAR` are that
marker prefixed with `l`, `t`, `s`, `v`, and `m`, respectively. The list prefix
alone also accepts the raw-bits widths `b8`, `b16`, `b32`, and `b64`:
`lb8`, `lb16`, `lb32`, and `lb64` denote lists of those types. The bare
`bN` types and their nonnumeric domain rules are unchanged.

| Sugar | Long form | Bracket rule |
| ----- | --------- | ------------ |
| `i8` … `u64`, `f16`/`f32`/`f64`, `d64`, `inf` | none: the bare marker is the type (the wrapped `numerus<W>` / `вещественное<W>` long form is rejected, `numeric_wrapper_retired`) | none (bare marker) |
| `cf32`, `cf64` | `complexus<f32>`, `complexus<f64>` (en `complex<f32>`, `complex<f64>`) | none |
| `lf32`, `lu32`, `li64`, … | `lista<f32>`, `lista<u32>`, `lista<i64>`, … | none |
| `lb8`, `lb16`, `lb32`, `lb64` | `lista<b8>`, `lista<b16>`, `lista<b32>`, `lista<b64>` | none |
| `tf32`, `tf32[2, 3]`, `ti64[N]` | `tensor<f32, _>`, `tensor<f32, [2, 3]>`, `tensor<i64, [N]>` | optional `Figura` |
| `sf32`, `sf32[2, 3]`, `si64[N]` | `sparsa<f32, _>`, `sparsa<f32, [2, 3]>`, `sparsa<i64, [N]>` | optional `Figura` |
| `vf32`, `vf32[4]`, `vu32[3]` | `vector<f32, [_]>`, `vector<f32, [4]>`, `vector<u32, [3]>` | optional single width |
| `mf32[4, 4]`, `mf16[2, 2]`, `mu32[3, 3]` | `matrix<f32, [4, 4]>`, `matrix<f16, [2, 2]>`, `matrix<u32, [3, 3]>` | **required**, two dimensions |

Bracket shapes: `[]` is rank-0, `[2, 3]` is a fixed shape, and no bracket infers
the shape (`_`). Matrix requires exactly two dimensions. Sugar never uses `<>`.
For non-width element types (e.g. `tensor<textus, [3]>`), use the full form.

Sugar is reserved in type syntax only — value identifiers named `tf32`, `lf32`,
`lb8`, `lb16`, `lb32`, `lb64`, etc. are unchanged. Bits widths take only the
list prefix: `tb8`, `sb8`, `vb8`, `mb8` (and their other bits-width spellings)
remain unknown type names. `inf` takes no prefix: `linf`, `tinf`, `sinf`, `vinf` and
`minf` are not sugar and stay ordinary identifiers (`sinf` and `linf` are
common names, and a tensor, sparsa, vector or matrix element may not be `inf`).

Parameterized integers are written `знаковый[W]` / `беззнаковый[W]` (en
`signed[W]` / `unsigned[W]`). Their static size width is in `2..=65535` for
signed and `1..=65535` for unsigned; static size expressions and size generics are
accepted. Assignments allow symbolic integer widening when the target width is
provably at least the source width in the same family, or strictly greater when
an unsigned value flows into a signed slot. The power-of-two byte/word shorthands `i8`/`u8` through `i512`/`u512` are canonical aliases for the
corresponding widths. Bare `signed` and `unsigned` default to `i64` and `u64`
on the host, but are refused in kernel signatures and bodies and as witnesses
for `<signed I>` and `<unsigned U>`. Symbolic widths are also refused in kernels.

Parameterized decimals are written `десятичное[W, S]` / `десятичное[S]` (en
`decimal[W, S]` / `decimal[S]`, where `decimal[S]` ≡ `decimal[64, S]`). Bounds:
`W ∈ 2..=64`, `S ≥ 0`, `10^S ≤ 2^(W - 1) - 1`; static size expressions and size
generics are accepted. `d64` is an alias for `decimal[64, 8]` / `decimal[8]`.
Bare `decimal` defaults to `d64` on the host, and is refused in kernel signatures
and bodies and as witnesses for `<decimal D>`. Symbolic decimals are also refused
in kernels.

`циклический<W>`, `saturatus<W>` and `exactus<W>` have no sugar; write
`циклический<u32>` / `saturatus<i16>` / `exactus<u8>` in full (the bare marker `u8`
already is the trapping `u8`).

**Spelling preference (author convention, not grammar):** general Faber code
tends toward the long collection form (`lista<u32>`) for readability; numeric/tensor-primary modules may
prefer sugar. Choose per module or file.

---

## Control Flow

### Conditionals

- `если a { … } иначе_если b { … } иначе { … }` is statement-only; neither `иначе_если если` nor `иначе если` parses.
- `когда c тогда a иначе b` (en `when c then a else b`) narrows like `если`. A scalar condition evaluates only the selected arm.
- Group it as a tighter operand (`E1864`): `k * (когда c тогда a иначе b)`. It fits full expressions, including either side of `⇇`.
- `когда(x)` can be a call. In an ambiguous `если`/`иначе_если` head the call wins only if the whole statement parses.
- Nesting in the condition or either arm is `E0382` (`conditional_nested`), even grouped or with mixed spellings.
- The formatter emits prefix syntax even from legacy `c ✓ a ✗ b`. `?:` and `sic`/`yields` are retired with migration hints; `✔` and `✘` get glyph hints.
- `тогда` takes one statement; `∴ e` means `тогда верни e`. `бездействие` is a no-op.

### Loops


- `пока` = while
- `для` heads are comma-separated clauses: each comma opens the next loop inward, outermost first, and binder groups follow the same order. In an `из`/`from` clause, one or more list sources are joined lockstep by `с`/`with`, with one same-clause binder per source joined by `с`/`with`. An `диапазон`/`range` clause can join range sources with `с`/`with`, with one same-clause binder per source; mixing `из` collection sources with range sources is refused by name. Statically known unequal range lengths are refused (`E0924 itera_lockstep_length_mismatch`), including an empty implied range paired with a nonempty range. MIR and Rust admit unknown lengths in range-only heads for runtime checking. Other targets retain `E0925 itera_lockstep_length_unproven` for unproven explicit-only heads. In MIR, a dynamic range head checks exact lengths before entering the body and traps on a mismatch, after evaluating each axis once in source order and validating its written step. List lockstep likewise traps on a runtime length mismatch. `при`/`at [..]` coordinates are named clause by clause, outer first, and one coordinate set is shared by all sources in a lockstep clause. Any written binder series opens with `пусть`/`let` or `изменяемый`/`mut` (`let mut` in English makes every head binder mutable). The entire binder series may be omitted when the body or a guard opens immediately after the head; every iterated value is then discarded. An empty typed constructor used as the source at a binderless `{}` boundary must be parenthesized, as in `for from (Empty {}) { … }`. Boolean `и`/`and` remains exclusively logical conjunction in source expressions without extra parentheses. `ссылка` remains a unary key loop and cannot occur in a comma head. A bare comma after a source is not a clause. `шаг` belongs to a range expression, as in `для диапазон 0 ‥ 10 шаг 2 пусть i { печатай i }`.
- In an `для ... поток` lane body, `верни поток` (en `return thread`) ends only the current lane from any depth, including inside nested ordinary loops. Lanes are independent, so plain `верни` stays forbidden there; `верни поток` is forbidden outside a lane and inside a nested closure or reduction body. It takes no value: lanes publish results through their stores. `продолжи` (en `continue`) also ends the current lane when used at that lane's top level.
- A host `для ... поток` lane body follows the kernel rules for effects and escaping errors. A direct host effect written in the lane body (such as `print`) is refused with `unproved_call_effect`, the same refusal the same effect gets inside a called helper. An error (`брось`/`throw`) that escapes the lane is admitted, and the winner is the lowest failing lane's first throw site in program order, identical at every thread count including 1. Outside `do batch` (`делай пакетно`, legacy `делай все`) it is delivered at loop completion to the enclosing `поймай`/`catch` or caller; inside `do batch` it is delivered at the next host read or the `do batch` handler. Writes to mutated targets from other lanes on a failing loop are unspecified (partial): only the winning error is deterministic, and backends are not required to roll back lanes after the failing one. Fatal faults are unchanged.

**Range step and direction (`range_tail`, `шаг`).** Explicit two-bound ranges
`a ‥ b` and `a … b` count up when `a <= b` and count down when `a > b`.
Their optional `шаг` step is a *positive stride* applied in that direction, so
`10 ‥ 0 шаг 2` yields `10 8 6 4 2`, `0 ‥ 10 шаг 2` yields `0 2 4 6 8`, and
`10 … 0 шаг 5` yields `10 5 0`. Equal two-bound ranges walk the ascending way
(`5 ‥ 5` is empty, `5 … 5` is the single value `5`). The step never changes
which endpoint an explicit range includes: `…` includes its end only when the
progression reaches it.

Implied-zero `exclusive n` (la `ante n`) and `inclusive n` (la `usque n`)
forms are strictly ascending in iteration and reductions. `exclusive n` visits
`i < n` and is empty when `n <= 0`; `inclusive n` visits `i <= n`, is empty
when `n < 0`, and includes `i = 0` once when `n = 0`. Literal and run-time
negative bounds are accepted. The end and any written step are evaluated once
at range entry; the step must be positive even when the bound is non-positive.
In a comma-separated loop head, each clause enters once per enclosing iteration;
its bounds and step are evaluated and validated then, and not at all if an
earlier clause is empty.
Zero or negative steps trap with `range step must be positive`. Empty implied-range reductions yield
the identity for `sum`, `product`, `count`, `all`, and `any`, and `none` for
`max`, `min`, and `first`.

A range value carries its step in its type: `range<T>` has step 1, and
`range<T, S>` carries the compile-time constant `S > 0`, as in
`let range<int, 2> evens ← 0 … 10 step 2`. A step in a value position must be a
positive integer literal; a run-time step remains inline in `for range` and
bracket windows and is rejected elsewhere (`intervallum_value_step_unsupported`).
A stepped range takes integer bounds only; an `instans` bound takes no step
(`intervallum_step_bound_not_integer`). The grammar admits a stepped range as
a clamp target (`↦` or `clamp`), in `inter` and `union`, and in equality
across different steps, but these are named rejections, never silent drops of
the step.

A range binder declared `изменяемый` is a fresh per-iteration copy of the walk's
counter. A write to it inside the body (`для диапазон 0 ‥ 6 изменяемый i { i ← i + 1 }`)
changes only the body's copy and never steers the loop, so the example visits
`0 1 2 3 4 5`. In an `для диапазон` product each binder is refreshed once per
iteration of its own axis.

**Iteration order.** A type whose order is part of its value iterates in that
order. `lista` iterates by index. `textus` iterates its characters in order.
`tabulae` (the ledger) iterates its entries in insertion order; updating the
value of an existing key keeps the key's position, and removing a key then
adding it again appends it. `tensor`, `vector`, and `matrix` iterate by index,
outer axis first (row-major). Two equal values always iterate identically; for
a `tabulae` the order is part of its value, so two ledgers with the same
entries in a different order are not equal.

`copia` and `tabula` iterate in unspecified order. The order is not promised
and not deliberately random; backends may differ. When order matters, sort
explicitly with the sort expression (`сортировка через возрастание из xs`; en `sort via asc from xs`, and `sort через asc ref m` for a map's keys), or use a `tabulae`. `≡` on these types stays structural and does
not depend on order.

**Set display.** `print`, a `§` hole in a template and a composite print show a
`copia` in the list shape: `[3, 7]` for a `copia<numerus>` and `["x"]` for a
`copia<textus>`. Each element renders exactly as it renders inside a `lista`,
through the display tokens of the code locale (`true`/`false`/`none`/`tuple`
in `en`, `истина`/`ложь`/`nihil`/`кортеж` in `la`); an empty set prints `[]`.
The element order is the set's iteration order above: unspecified, not
promised, and not sorted by the print. A program that needs a stable printed
set sorts a list first (`s ↦ lista<T>`, then `.sort()`). A conforming target
prints the same list shape up to element order.

There is no iteration interface. `для из` works on the built-in iterable
types and on cursors. A user type that should be iterable exposes an ordinary
method that returns a cursor (`для из arbor.nodi() пусть n`); nothing is
called implicitly.

**Changing the collection inside its own loop.** The rule is about the shape of
the collection being walked (how many entries, in what order), not about what
is inside an entry.

- A method that changes the shape or order of the collection, called directly
  on that collection inside its own loop, is rejected
  (`SEM011 loop_collection_shape_change`). That covers `lista` `appende`,
  `extende`, `decapita`, `detrahe`, `inverte` and `ordina`, `copia` `adde` and `dele`, and
  `tabula` `pone` (even when it would only update a value) and `dele`. A
  worklist that must see its own additions uses a queue with `пока`.
- A bracket store is not checked at compile time. `xs[i] ← v` and `m[k] ← v`
  are accepted inside the loop. A bracket store that adds a key to a `tabula`
  or `tabulae` during a loop over it traps with `map changed size during
  iteration`, the same on every target.
- A change through another name for the same collection, through a method on
  an object that holds the collection, or through a function the collection is
  passed to is not guarded at compile time or at run time. Behaviour may differ
  between targets: on an append, some targets cover the entries present when
  the loop started and others also visit the new entries; on a removal, a
  target may skip an element or trap. Do not file such a difference as a
  defect; it is a known, accepted gap that may be closed later.
- Updating the elements themselves is never covered by the rule. A loop over a
  `lista` of objects that passes each object to a function as `mut` keeps
  working.

### Switch/Match

`сопоставь` is a statement, not an expression. A value chosen by a match comes
from a function whose arms each `верни`. The compiler checks exhaustiveness
and definite return, and the function can be tested on its own.

Coverage is checked as a pattern matrix. Each scrutinee has a space: the
variants of an `перечисление` or `объединение`, the members of a union, and `bivalens`
as the closed set `{истина, ложь}`. A match over several scrutinees is
checked over their product, so `сопоставь a с b` over two `bivalens` values
needs all four combinations or a `прочее`. A missing variant or combination is
an error that names one uncovered case. The multi-subject form parses today —
subjects and an arm's patterns are separated by `с`
(`случай истина с ложь`) — and its coverage is checked over the product,
but its lowering is **admitted, not shipped**: the Rust
emitter lowers it, while the MIR runner, TypeScript, Go and Haskell reject it (for example `unsupported MIR lowering: multi-subject сопоставь before
switch MIR lowering`). Open types (`numerus`, `textus`, …)
are complete only with a catch-all arm. When coverage cannot be computed for a
pattern kind, the compiler warns that it was not checked; it is never silent.
`выбери` keeps its switch meaning: over an open domain, a missing `прочее` is
an implicit no-op default, while a closed domain is checked.

### Pattern Matching

Patterns are flat. A `случай` arm names one variant and binds its fields, or names one literal
value; it does not match inside those fields. Nested patterns are left out for
simplicity, not because they cannot be checked: a `сопоставь` inside an arm is
two flat exhaustive switches.

An arm names a member of the scrutinee's closed set. A bare name that is not a
member is rejected (`SEM010 discerne_arm_not_member`); it never becomes a
binding, and the diagnostic names the set's members and the nearest member
spelling when one is close. `_` matches anything, and `прочее` is the default
arm; those are the only two wildcards. How the parser classifies an arm name
internally (a type name, a variant name, or a plain identifier) is not part of
the language.

A negative number pattern is written with a leading minus (`случай -1`,
`случай -∞`). The lexer never signs a number, so the pattern claims the sign;
`-` before anything else is not pattern syntax.

`сопоставь` matches a closed set and nothing else: the variants of an `перечисление` or
`объединение`, or the members of a union (`случай numerus пусть n` over
`numerus ∪ textus`). It is not a generic "match this thing" keyword. A type
pattern that is not a member of the scrutinee's closed set is rejected
(`SEM010 discerne_pattern_not_in_closed_set`). That covers numeric-width
patterns (`случай u32` over a `numerus`) and length-shaped patterns (`случай
lista<numerus, [4]>` over a `lista<numerus>`; bounded `textus` and `ascii`; tensor figures). Ask an integer's width or range with a `⊨` type test,
and ask a length with `.longitudo()` in a `если`.

There are no range patterns (`случай 1 ‥ 5`). Test the range with `если` inside the
arm.

A NaN pattern is rejected. NaN never equals itself, so it could never match;
test for NaN with `если` instead.

### Guards

Match arms have no guards. `сопоставь` is one arm per variant, and a guard
would split one variant's logic across several arms. Nest a `если` in the arm
instead.

### Destructuring Extraction

Destructuring is flat. A nested pattern such as `[[a, b], c]` is rejected;
destructure the outer value, then the inner one on another line.

Parameters are not destructured. A pattern in a parameter slot would hide the
parameter's type from a type-first signature. Destructure in the body.

A rest binding (`остаток`, en `rest`) depends on the subject: an array subject
binds the tail; a labeled tuple subject binds a tuple of the labeled elements
not bound by name; a genus or record subject binds the fields not bound by
name as an anonymous record, printed in record form without a genus name
(`{ name = value, … }`). The genus
case needs the subject's record type to be known at lowering — from an
explicit type annotation or a declared callable return; a subject whose type
is not known binds the whole value unchanged.

### Control Transfer

`прерви` and `продолжи` take no label. They apply to the nearest enclosing loop.
A nested search that needs an early exit from an outer loop becomes a
function that `верни`s.

- `верни жди <expr>` awaits a compatible promise and returns its success
  value from a `асинхронный` function.
- `жди` awaits a compatible promise to completion and discards any success
  value.
- `уступи` is statement-initial yield from `генератор` / `асинхронный генератор`; it is not an
  expression-form await.
- `уступи жди` awaits a compatible promise and yields its success value
  from a `асинхронный генератор` function.
- Await is statement-boundary only: bind with `← await` / `↢` or lift it.

---

## Error Handling


- `поймай` attaches to the structured forms whose productions name `catchClause`: conditional arms, `пока`, `для`, `выбери`, and `делай`. It does not attach to arbitrary bare blocks.
- Use the explicit do block when a standalone block needs a handler: `делай { ... } поймай err { ... }`.
- `брось` = throw (recoverable), `паника` = panic (fatal).
- A same-line `если <expr>` guard on `брось` and `паника` is line-sensitive parser sugar: `брось val если cond` desugars to `если cond { брось val }` at parse time. Its canonical, compression-safe spelling is the expanded `если` block. A source compressor must expand this sugar before removing line breaks; the guarded shorthand remains under language review.
- `утверди` is a runtime invariant check. It desugars conceptually to `паника "msg" если !cond`, with the positive condition kept in source form and the inversion applied during lowering. The optional particle is `паника` (en `panic`): `утверди cond паника msg` / `assert cond panic msg`. Bare `утверди cond` stays legal. An `утверди` failure is fatal and uncatchable by `поймай` (it lowers to a panic, not a `Result`-channel error); in test context the harness isolates each `тест` so a failed assertion ends that test without ending the suite.
- `требуй` is the recoverable require statement (en surface `require … throw …`), the typed-error-channel twin of `утверди`. `требуй cond брось err` desugars to `если non (cond) { брось err }` at lowering; the thrown value enters the function's `⇥ E` channel and is catchable by `поймай`/`делай`, unlike `утверди` (fatal). A `требуй` statement in a `⇥`-less function is a compile error, same as `брось`. The particle is `брось` (en `throw`) and is required.

- `отклони` is the reject statement (en surface `reject … throw …`), the boolean opposite of `требуй`. `отклони cond брось err` desugars to `если (cond) { брось err }` at lowering — it throws when the condition holds, where `требуй` throws when it fails. The thrown value enters the function's `⇥ E` channel and is catchable by `поймай`/`делай`. A `отклони` statement in a `⇥`-less function is a compile error, same as `брось`. The particle is `брось` (en `throw`) and is required.
- `@ conversio` (en `@ conversion`) on a top-level `функция` declares an admitted error conversion: the parameter's type is the source error, the return type is the destination, and the compiler enrolls that ordered pair so a propagating `⇥ E` failure converts at the boundary instead of needing a per-caller wrapper. The marker is bare and the conversion is an ordinary function outside any union body; only a direct (source, destination) row is admitted — a missing row fails closed and is never auto-composed into a chain. The earlier union-arm form (the marker carrying a payload inside a `объединение` body) is retracted.
---

## Expressions

### Operators (by precedence, lowest to highest)


**Postfix tensor transpose (`⊺`, U+22BA):** `value ⊺` is rank-2-only
sugar for the existing `transpose` intrinsic and `Transpose` plan entry. It
maps `[M,N]` to `[N,M]`; rank-1 is a permanent decline because there is no
row/column distinction, while rank-3+ waits for a batched-transpose consumer.
The precedence interaction with parse-only gradient selection is settled law,
not an open fork: `a ⋅ b ⊺ ∇ [x]` parses `(a ⋅ b ⊺) ∇ [x]`, so the transpose
suffix is consumed before the selection suffix. `ᵗ` and `⊤` are refused as lookalikes for `⊺`; `ᵀ` is retired.

**Hadamard divide (`⊘`):** `a ⊘ b` is element-wise division, the divide
companion of `⊙`. It binds at the multiplicative tier with `*` and the other
glyph products, left-associative.

**Math constant (`π`):** `π` is an exact real literal, rounded once into
its receiving width: `3.141592653589793` in `f64`, `3.1415927` in `f32`,
and `3.14159265` in `d64`. Without an expected type it is `f64`. The glyph
`ℯ` is an ordinary identifier normalized to `e`; use `exp 1.0`, `exp x`,
or `x.exp()` for natural exponentials. There is no implicit multiplication:
`2 * π * r`, never `2πr`. Faber re-emission keeps the π glyph.

**Prefix math words (`иначе_если x`):** the twelve trigonometric functions read as
prefix words that bind like the radicals, so `иначе_если x * y` is `(иначе_если x) * y` and
`иначе_если (x * y)` takes the parenthesized operand. A word is sugar for the method
of the same name exactly where that method is legal: `иначе_если x` is `x.иначе_если()`,
`atanh x` is `x.atanh()`, and the same holds for `exp x`, `ln x` and `abs x`
(`x.exp()`, `x.ln()`, `x.abs()`). The set is closed: `иначе_если cos tan`, the inverses
`asin acos atan`, the hyperbolics `sinh cosh tanh` and their inverses
`asinh acosh atanh`, plus the exponential `exp`, the natural logarithm `ln`,
the absolute value `abs`, `sigmoid` and the reciprocal square root `rsqrt`. All
seventeen are standard math names and canonical catalog keys, untranslated
across locale packs, as are `sqrt`, `cbrt`, `log10`, `sign`, `floor`, `round`,
`ceiling`, `truncate`, `power`, `clamp`, `rank`, `norm`, `ldexp`, `fma`,
`lerp`, `gelu` and `silu` (`gelu` and `silu` are float/tensor methods, not prefix words). `abs` keeps the receiver's meaning: on an
integer it is the integer `abs`. A word is
a prefix only in a unary operand slot, before a token on the same line that
can only start an operand: a non-keyword name, a number, `(`, a radical or a
rounding opener. Whitespace is required except before `(`, so `иначе_если(x)` and
`иначе_если (x)` are both prefixes. The word is never reserved, but a shadowing
binding causes its prefix forms to be refused with `E0504`.
Operand uses still refer to the binding: `иначе_если - x` is subtraction, `иначе_если(-x)` /
`иначе_если (-x)` is the math form, and the ambiguous tight form `иначе_если -x` (whitespace
before `-`, none after `-`) is rejected at parse time with `E1831`
(`math_word_tight_minus`). Multi-operand elementary math stays in method
form: `y.atan2(x)`, `y.hypot(x)`, `x.ldexp(k)`, fused multiply-add `a.fma(b, c)`
(single rounding in the receiver's float format; never expanded to separate
multiply and add), and linear interpolation `a.lerp(b, t)` (`a + (b - a) * t`,
accepting a scalar broadcast or equal-shaped weight `t` on shaped receivers).

**Radical prefixes (`√` `∛` `∜`):** the radical glyphs are spaced prefix sugar
and bind like unary `-` / `∼`, so `√ x + 1` is `(√ x) + 1`. `√` is sugar for
`.sqrt()` exactly where that method is legal (floats, float tensors, and `d64`
or bare `decimal`, where it returns the half-even square root at the operand's
own scale and takes a fatal arithmetic fault on negative inputs; an integer or
non-`d64` decimal operand is the `.sqrt()` error), `∛` is the real cube root of
the new `.cbrt()` (`∛ -8.0` is `-2.0`), and `∜` is `.sqrt().sqrt()` (NaN for
negative floats, fatal fault for negative `d64`). They are locale-invariant
math glyphs with no word twin.

**Rounding delimiters (`⌊x⌋` `⌈x⌉` `⌊x⌉`):** the paired rounding glyphs are
infallible sugar for `.floor()`, `.ceiling()` and `.round()` (nearest, ties to
even), alongside `.truncate()`. On both scalar floats/`d64` and float `tensor`,
`vector`, and `matrix` receivers, they yield an uncommitted whole number
(`ℝ → ℤ` with `ℤ ↪ ℝ`): unconstrained results default to `signed` (same-shape
`signed` for shaped receivers), integer destinations materialize directly under
their width and store policy, and float destinations or float peers (such as
`t - ⌊t⌋` or `out ⇇ ⌊x⌉`) embed directly in the target float carrier without an
`i64` detour. `.sign()` lifts elementwise preserving the float element type.

**Tensor edge policies:** `source.shift(offsets).edge<Policy>()` resolves the
out-of-bounds cells of a shifted tensor view. The policy is a type argument:
`clamp`, `wrap` and `reflect` are built-ins, and a custom policy class can
supply a coordinate remap and optional value transform. English spells the
method `edge`; Latin retains `limes`. This locale projection changes no policy
semantics.

**Tensor lifting (FLD K4, K5):** the scalar operators lift to tensors elementwise with no grammar change. Shipped: `+` and `-` (binary and unary) against a scalar or an equal-shape tensor, `*` by a scalar, `/` and `%` by a scalar, `÷` on any shape (with the per-element result widths of the [Numeric model](#numeric-model)), `⊔`/`⊓` tensor against tensor, the comparisons `≺ ≻ ≼ ≽ ≅ ≇` (each yields a `tensor<bivalens>`; `≡` and `≢` compare whole tensors and yield one `bivalens`), the logic operators `и` / `или` / `¬` on `tensor<bivalens>`, boolean-tensor mask conditionals (both arms evaluate), and `либо каждый v` (en `coalesce each v`) when the elements are nullable: each nihil cell becomes the cell value `v` (`tensor_coalesce_element_nullable_required` when no cell can be nihil). A plain `либо` acts on the whole value, and a tensor is never nihil, so `t либо v` on a tensor is `tensor_coalesce_requires_each` (ruling 2026-11-16). The math methods `abs sqrt rsqrt cbrt exp ln log10 иначе_если cos tan asin acos atan sinh cosh tanh asinh acosh atanh exp2 log2 expm1 log1p sign floor ceiling round truncate` (canonical standard names, untranslated in every locale pack) and the rounding glyphs `⌊x⌋` `⌈x⌉` `⌊x⌉` lift the same way, alongside `atan2`, `hypot`, `ldexp`, fused `fma`, and `lerp` (scalar broadcast or equal-shape weight); the float functions need float elements, and a user function is never lifted (`tensor_function_not_lifted`). Tensor `≈`/`≉` are deferred (`tensor_approx_comparison_deferred`), and `*` or `/` between two tensors (or any two aggregates) is rejected naming the glyph (`tensor_multiply_requires_glyph`, `elementwise_division_requires_glyph`): write `⊙ ⊘` per element or `⋅` for contraction. Lifting runs on the MIR runner (the math methods also lower on Rust); every other emitter fails closed (`tensor_lift_unsupported_on_target`). A numeric `list` takes the same per-element comparisons `≺ ≻ ≼ ≽ ≅ ≇` against a list of equal length or a scalar and yields a `list<bivalens>`; `≡` and `≢` stay whole-value, and a list of bits has whole-value equality only (`lista_bits_whole_equality_only`).

**Integer-target cross-entropy:** `logits.cross_entropy(ids[, weights])` takes float logits `[B,V]`, `i32`/`u32` IDs `[B]`, and matching float weights `[B]` (default 1). Returns the weighted mean of `logsumexp(row) - row[id]`. Zero weights skip reads and give exact zero gradients. Invalid active IDs, negative/nonfinite weights, and overflowing or zero totals fault. The fused device ABI is `f32`, with logits-only AD; dense is separate.

**Division (`/` and `÷`):** both bind at the multiplicative tier with `*`,
left-associative. `/` floors on integers and `%` takes the divisor's sign; `÷`
is true division and yields a float (`f32` for 8- and 16-bit integer operands,
`f64` otherwise). See [Numeric model](#numeric-model).

**Real–complex arithmetic:** `+`, `-`, `*`, `/`, and `÷` accept a complex
value and a signed binary float of the same component type, in either order.
The real operand is lifted to a complex value with a zero imaginary component;
unequal widths are `E1119 complex_operand_mismatch`. Numeric literals in these
operations are shaped to the complex operand’s component type.

**Extrema (`⊔` / `⊓`):** `a ⊔ b` is the maximum and `a ⊓ b` the minimum of
two values. They are pure arithmetic operators at the additive tier with `+`
and `-`, left-associative: `a ⊔ b ⊓ c` is `(a ⊔ b) ⊓ c`.

**Into (`⇇`):** The `(value, target)` pair determines the operation. For tensors, `target ⇇ value` copies into existing storage without replacing it. It binds above assignment and below ternary: `output ⇇ (q ⋅ kt) ⊙ s` copies the whole product. The destination is a writable local, parameter or field, or an inline leading-axis index, sized slice or explicit `formata` (en `view`) on such storage. Immutable storage is `copy_into_target_immutable`; saved views, strided views and two-argument slices are `copy_into_target_view`. Inline windows also check as `mut` arguments of the window's shape. Source and destination must have equal element types and shapes (`copy_into_type_mismatch`, `incompatible_tensor_index`); symbolic shapes compare in declared-symbol space. A runtime mismatch traps. Direct and saved windows alias their whole backing root, including `←` aliases; overlapping copies are `copy_into_alias` even at different offsets. Value-position `view<_>()` remains fresh. These rules admit windows without implementing their lowering. Whole-tensor `←` rebinds a host parameter; it cannot rebind a kernel output buffer (`mut_tensor_param_rebind`).

When `target` is a `Sink<T>` — a type that declares the sinking contract, or a list, set or channel send view that sinks — `target ⇇ item` adds one item to the sink, and is the trapping operator counterpart to `target.sink(item)` (not failure-preserving sugar: `target.sink(item)` checks and reports on `⇥ E`, while `target ⇇ item` traps on write failure; do not rewrite one into the other when failure handling matters). The item must be exactly the sink's element type `T`, with no implicit conversion, so after `import from "norma:console"`, `console.out ⇇ "§"(n)` and `console.err.sink("warning: §\n"(name))` are legal while `console.out ⇇ n` is not. A sink writes exactly what it is given; no sink adds a newline or any other framing. Writability is checked as for `target.sink(item)`: a `let` list cannot be mutated, while a module constant of a stateless sink is accepted; an `⇇` into a collection inside a loop over that same collection is `loop_collection_shape_change`, the same as `append`. A channel's send view implements `Sink<T>`, so `m ⇇ "ping"` is legal.

Undefined pairs report `into_pair_undefined`. Lists use `⇇` for item insertion and `←` for whole-list rebinding; scalars, vectors and matrices use `←`. The `⇇` statement yields `vacuum`: `a ⇇ b ⇇ c` is `copy_into_chain`, and `x ← a ⇇ b` is `copy_into_value_used`. A callable target is `transfer_sink_retired`. The parser recovers from `⇜` with `sink_into_glyph_retired` (use `⇇`); mixed chains are still `copy_into_chain`.


**Conversion-directed assignment (`↤` / conversio-assign):** `place ↤ value`
evaluates the right side, converts it to the statically known type of the left
place through the existing `↦` route, then assigns. It binds at the same
precedence as `←` and is right-associative; the `⊥` default (`inline_default`)
is **legal only on `↤`** — a `⊥` after ordinary `←` is rejected, and in a
right-associated `↤` chain the default attaches to the nearest `↤`. The
operator is preserved verbatim through syntax and emission; it is never
rewritten to `←` or `↦`. Typed `константа`/`изменяемый` initializers accept `↤`
(convert to the written type, then initialize); `константа _`, `пусть`, and untyped
destructuring have no concrete destination and are rejected.

The rounding hint on `↤` takes the same `через` word as `↦` (`через floor|ceil|half_even|trunc`): `a ↤ x через trunc ⊥ 0` converts `x` to the type of `a` with the hint, and the clause binds tighter than the `⊥` default.

`⊨` and `⊭` test a type — including a declared or imported one —
and never inspect float bit patterns or convert values. A value spelling on the
right is rejected in the reader's own words (`E1133`), pointing at the equality
family; in particular `∞` and `NaN` are values, not types. Float scalar
classification uses the zero-argument Boolean methods `x.finite()`,
`x.infinite()`, and `x.nan()` (mirroring `char` classification methods such as
`c.digit()` and `c.ascii()`), each evaluating `x` once across host and kernel
targets. The null type is the one type spelling that also
names a literal slot: `x ⊨ nihil` tests the null *type*, while the null *value*
is `нуль` (`null` in the English reader).
Use `≡` / `≢` for structural value equality, `≅` / `≇` for promoted exact equality (same value after numeric widths join), `≈` / `≉` for fuzzy equality (tolerance match with Python-isclose defaults: rel_tol 1e-09, abs_tol 0.0), and `↦` for runtime conversion.

Retired predicate keywords are not prefix unary syntax. Use `expr ≡ истина`,
`expr ≡ ложь`, `expr ≡ нуль`, `expr ⊨ nihil` (the null *type* test),
`expr ≺ 0`, or `expr ≻ 0`.

The ASCII spellings `<` and `>` are not comparison operators — they are generic delimiters only. The parser rejects one in comparison position with `PARSE030 comparison_ascii_retired` (operator ruling TZ-2); write `≺` and `≻`.

Ordering comparisons (`≺`, `≻`, `≼`, `≽`) between two `textus` values compare
the whole strings in Unicode code-point order. They do not use locale
collation.

**Membership (`∈`, `∉`).** `x ∈ xs` tests whether `x` is an element of the
right operand and `x ∉ xs` is its first-class negation (not sugar over `¬`);
both sit in the comparison tier with `≺ ≻ ≼ ≽`. One operator covers two
meanings, chosen by the type of the right operand: a collection (key
membership for a `tabula`) or a range. The glyphs have no ASCII spelling, and
they never apply to text: a `textus` right operand is rejected with a
diagnostic that points to the `contains` method. The former keywords `intra`
and `inter` are retired from the grammar.

**Set and range inclusion (`⊂`, `⊆`, `⊃`, `⊇`).** `a ⊂ b` (strict subset /
strict sub-interval), `a ⊆ b` (subset or equal / sub-interval or equal),
`a ⊃ b` (strict superset / strict super-interval), and `a ⊇ b` (superset or
equal / super-interval or equal) sit at the comparison tier alongside
`≺ ≻ ≼ ≽ ∈ ∉` with no ASCII spelling. They are backed 1-to-1 by the methods
`subset`, `subseteq`, `supset`, and `supseteq` on matching-element `copia<T>`
pairs (`(copia<T>, copia<T>) → bivalens`) and matching-bound unit-step
`intervallum<T>` pairs (`(intervallum<T>, intervallum<T>) → bivalens`). Range
inclusion compares represented point sets, accounting for inclusive (`…`) vs
half-open (`‥`) endpoints and empty ranges. Non-set/non-range operands report
`SEM010 inclusion_requires_set`, mismatched element or bound types report
`SEM010 inclusion_operand_type_mismatch`, and stepped ranges report
`SEM010 intervallum_value_step_unsupported`.

**Format operator (`¶`, U+00B6):** `value ¶ "spec"` renders a
built-in value as `textus`. It pairs with `§`: `§` marks *where* a value
goes, `¶` says *how* it is shown — `"Summa: §"(pretium ¶ ".2")`. `¶` is an
**operator, not an arrow**, because it cannot fail: it is a pure
computation like `+` or `≡`, with no state change, no control flow, and no
failure path. A malformed spec, or a spec that does not fit the left side's
type, is a compile error (pass 1 checks only that a literal is present; pass
2 validates the spec against the left side's type) — a computed spec is
rejected. `¶` binds looser than arithmetic and tighter than comparison
(`a + b ¶ ".2" ≼ 100 ¶ ".2"` is `(a + b ¶ ".2") ≼ (100 ¶ ".2")`) and does not
chain (a second `¶` is `format_chained`). `¶` stays closed to built-in types
(numbers, `textus`, `instans`); a user type formats through an ordinary
function. Holes (`§`, `§N`, and the named form) stay pure substitution and
gain no spec slot.

The spec vocabulary is one fixed pattern for every type, each type accepting
only the parts that make sense: `[fill][align][sign][0][width][.precision][kind]`.

- **Numbers:** `.2` precision (`12.50`; integers pad too, so `42 ¶ ".2"` is
  `42.00` and integers/floats line up in one column); width (`"5"` →
  `   42`, right-aligned by default); `0` zero-pad (`"05"` → `00042`); `<`
  `>` `^` align, with an optional fill character before the align (`"*^7"` →
  `**42***`); `+` always shows the sign; integer kinds `d` (decimal), `x`/`X`
  (lower/uppercase hexadecimal), `b` (binary), and `o` (octal); `e` is
  scientific for numbers. Parts are combinable (`"08x"`). Radix kinds including `d` reject
  precision and format negative values as a sign followed by the magnitude.
- **`textus`:** fill, align, width, and `.N` — **truncate to N characters**
  (`littera`), following C `%.3s` / Python `{:.3}` / Rust `{:.3}`
  (`"Aurelia" ¶ ".3"` = `Aur`). `.N` is precision on numbers, maximum length
  on text — the same split those languages use.
- **`instans`:** named presets only (`iso`, `date`, `time`); no
  strftime-style patterns (norma work, if ever).
- **Left out on purpose:** thousands separators (country-aware, so library
  work, not this operator) and computed specs.
- **Split from `↦`:** `↦ ascii[N] через hex` is exact conversion — fixed width,
  fails if the value does not fit; `¶` is display — width is a minimum that
  grows to fit, and never fails.
- **No word twin:** `¶` is the same glyph in every locale.
- `d64` decimals print as decimal numbers: with a spec, exactly what the
  spec says (`12.5 ¶ ".2"` is `12.50`, digits cut below the carrier's scale
  round half-even); without one, the shortest form with trailing zeros dropped
  (`12.5`, `12`).

**Edge-case outputs:** `NaN` / `∞` / `-∞` print as `NaN`, `∞`, `-∞`
(precision does not apply); a negative number in hex/bin/oct prints sign plus
digits (`-42 ¶ "x"` = `-2a`), not two's complement (`↦ ascii[N] через hex` stays
the strict tool and rejects negatives); `textus` width counts `littera`
(characters), not screen columns (an emoji with a skin-tone modifier counts as
2; screen-width alignment is library work); `instans` outside years 0–9999
with `"iso"` uses ISO 8601's extended form (`+10000-01-01`).

**Static type ascription (`∷` / verte):**

The `∷` glyph (U+2237, "proportion") explicitly ascribes a target type to an expression. Use it when the source expression already exists and the compiler needs a static target shape:

- Primitive/alias → cast (no runtime effect): `data ∷ textus` → TypeScript: `(data as string)`
- Built-in collection → target-shaped collection value: `[1, 2, 3] ∷ lista<numerus>`
- Variant expression → enum/interface target ascription: `вариант Click { x ← 10 } ∷ Event`

Prefer typed construction for ordinary `класс` values and `vacua` for ordinary empty collection values:

```fab
sit _ point ← Point { x ← 10 }
sit lista<numerus> xs ← vacua
```

Only the `∷` glyph is accepted as the postfix static type-ascription operator. The Latin forms `qua`, `innatum`, and `novum` were aliases and have been removed (see verte-alias-clean-break).

**Shaped conversion:** `value ↠ ElemType` names a scalar element type and
preserves container family and shape; `place ↞ value` and typed `пусть`/`изменяемый`
initializers use the declared shape. Both mirror scalar `через` and `⊥` tails;
assignment is right-associative and needs a concrete place. Fixed-rank numeric
or complex tensors, vectors and matrices qualify (CLIF converts both complex
components; other targets fail closed). Each element uses scalar conversion and
default rules. Same-family `↦`/`↤` are rejected; cross-family, codec and
capacity conversions use scalar arrows.

**Runtime conversion (`↦` / conversio):**

The `↦` glyph (U+21A6, "rightwards arrow from bar") is the runtime value conversion operator. Unlike `∷` (compile-time cast), this performs actual parsing/conversion that can fail:

- `"22" ↦ numerus` → Rust: `"22".parse::<i64>().unwrap()`
- `"bad" ↦ numerus ⊥ 0` → Rust: `"bad".parse::<i64>().unwrap_or(0)`
- `42 ↦ textus` → Rust: `42.to_string()`
- `n ↦ ascii[N] через hex|bin|oct` — shipped; fixed-width lowercase digits, zero-padded to `N`, with overflow and negative sources rejected.
- `n ↦ ascii[_] через hex|bin|oct` — shipped for const-foldable numerus sources; the hole is solved to the source digit count. Runtime sources leave the hole unsolved and require explicit `N`.

**The `через` clause.** A convert hint is a clause on the conversion, not a type argument: `"ff" ↦ i32 через hex`, `65 ↦ littera через code`, `lista<b8>[0 ‥ 2] ↦ u16 через le ↦ b16 ↦ f16 ↦ f32`. The grammar is `conversio_expr := '↦' type_annotation via_clause? inline_default?` and `via_clause := 'через' IDENTIFIER`.

- `через` is contextual: it is claimed only on the conversion's own line, immediately after the target type. Everywhere else it is an ordinary identifier (radix corpora contain 186 real uses of `через` as an identifier: gradus 129, examples 29, inferentia 26, norma 2).
- The hint (`hex`, `bin`, `oct`, `be`, `le`, `code`, or the rounding words `floor`, `ceil`, `trunc`, `half_even`) is a tokenless, contextually claimed policy word that selects the conversion row, or an enclosing `<через V>` policy parameter (forwarded and substituted at specialization). It is not part of the target type. Like every other built-in word it is lower case and carried by the installed pack's lexicon (see Identifier Naming); the word `через` itself is per-locale (`через` in en and la).
- An unbounded `<через V>` policy parameter in a conversion `через` clause is validated at specialization against the concrete conversion rows (operation, operand/result types, capacity, and fallibility); an incompatible binding is `SEM016` `conversio_via_policy_param_mismatch`. Its failure context must stay policy-independent (an inline `⊥` recovery, an explicit `⇥ E`, or a concrete catch channel); a bare deferred conversion inside an inferred error sink or `перехвати` trap hole is `SEM016` `conversio_via_policy_param_inferred_sink`.
- The clause binds tighter than the `⊥` default: `x ↦ u32 через hex ⊥ 0` is `(x ↦ u32 через hex) ⊥ 0`. Conversions chain, each hop with its own clause.
- Whether a hint is known, and whether the target takes one, is semantic (lowering and typechecking), not grammar.

**Retired spellings.** Previously, a hint was written as the second type argument of the `↦` target (`ascii<N, hex>`, `littera<code>`) or as a bracketed tail (`lista<b8, 16><le>`). Both are rejected at parse time (`conversio_hint_type_argument`, `conversio_hint_tail_argument`); the `через` clause is the only spelling.

The hint selects the conversion row. `hex` / `bin` / `oct` / `be` / `le` / `code` are tokenless, contextually claimed policy words in the `через` clause, not new `baseType` productions. For ascii output, `hex` / `bin` / `oct` select the lowercase fixed-width digit pack; the hint is not part of type identity. Target support is not a grammar production (see Target Support).

- `"ff" ↦ i32 через hex` — shipped; text parse at radix 16 (`bin` = 2, `oct` = 8). hex/bin/oct text parse is unchanged by endian hints.
- `lista<b8>[lo ‥ hi] ↦ W через be` / `… ↦ W через le` — endian unpack of an exact-width window (`W` is `i16` / `i32` / `i64` / `u16` / `u32` / `u64`; window length 2 / 4 / 8). Shipped on rust, the MIR runner, Go, and TypeScript. TypeScript `i64`/`u64` stay fail-closed (JS number is not exact). A `lista<b8>` itself has no endian; `lista<b8> ↦ u32` without `через be` / `через le` stays rejected. A short window fails (no pad).
- `lista<b8>[lo ‥ hi] ↦ f32 через be|le` / `… ↦ f64 через be|le` — shipped alongside the integer rows (float endian unpack of an exact-width window, 4 / 8 bytes; same fail rules: exact window required, a short window fails, `через be` / `через le` mandatory).
- `lista<b8> ↦ tensor<E, [d1, …, dk]> через le` / `… через be` — bulk faithful reinterpretation of a byte string as a typed tensor (shipped on the checker and the MIR runner). The source is `lista<b8>` or the bounded `lista<b8, [N]>`; each target extent is a literal or a run-time size read from an in-scope binding (`size n`, la `magnitudo n`); `E` is `u8` / `i8` / `i16` / `u16` / `i32` / `u32` / `i64` / `u64` / `f32` / `f64`, or a genus with a fixed byte layout (a record row, below). The `через le` / `через be` hint is required for every element wider than 8 bits (no hint, or any other hint, is `SEM016` `list_b8_to_tensor_unspecified`; an element outside the set is `list_b8_to_tensor_element_unsupported`) and is optional on an 8-bit element (`u8`, `i8`), which has no byte order: a lone `через le` or `через be` there is a no-op, so width-generic byte decoding holds at 8 bits too. Element `i` occupies bytes `[i·w, (i+1)·w)` for element width `w`, in row-major order (last index fastest), read in the byte order of the hint. It is pure bit reinterpretation with no numeric conversion: NaN payloads, `-0.0` and subnormals survive exactly, as in the scalar window rows. The byte length must be exactly `product(shape) · w`, with no truncation and no padding; a mismatch is a recoverable error (`поймай`, `⊥` and `⇥` apply, and outside `main` a bare `↦` needs a handler), and a compile error (`SEM016` `list_b8_to_tensor_length_mismatch`) when the source length is statically known (a `|...|` literal or a constant window). A run-time extent (`tensor<f32, [2, size n]>`, with `n` an in-scope binding) is checked when the conversion runs: the byte length must equal `product(shape) · w` for the extent values at that point, with the same recoverable error on a mismatch as for literal extents. On Rust a `size` parameter or an expression extent (`size (n - 1)`) is still declined by name (`rust_list_b8_to_tensor_runtime_extent_unsupported`); read a local binding instead. The reverse is the whole-tensor byte encode, `tensor<E, shape> ↦ lista<b8> через be|le`: every element, in row-major order, becomes its `E`-width bytes in the byte order of the hint, so the byte count is the element count times the width and a round trip returns the tensor (shipped on the MIR runner and Rust; Go, TypeScript, Swift and several MIR targets decline it by name). The list form `lista<E> ↦ lista<b8> через be|le` below is its list counterpart. A genus element (`tensor<Block, [n]>`, where `Block` is a non-generic genus whose fields all have a fixed size: sized numerics, register vectors and fixed-size `lista<…, [N]>`; a nested genus, text or a nullable field has no fixed layout) is a record row: it takes `через le` only, because the row's byte image is the little-endian layout of its fields (`через be` is `SEM016` `list_b8_to_tensor_record_big_endian`, and no hint is `list_b8_to_tensor_unspecified`). The row width comes from that layout, so the byte length must be a whole number of rows and exactly `product(shape) · row width`; the checker cannot see the layout, so every length mismatch is a recoverable run-time failure with a stable issue (`runner_list_b8_to_tensor_record_truncated`, `…_trailing_bytes`, `…_misaligned`, `…_overflow`), and a genus with no fixed layout is refused by name (`list_b8_to_tensor_record_layout_refused`). The runner keeps the rows as the bytes and decodes one only when an element is read; a field store through an element (`t[[i]].f ← v`, also `↑`/`↓`) decodes the row, changes the field and stores the whole element back into the tensor, so the write is never lost. Worked example: `|00 00 80 3f 00 00 00 40 00 00 40 40 00 00 80 40 00 00 a0 40 00 00 c0 40| ↦ tensor<f32, [2, 3]> через le` prints `[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]`, and `|01 02 03 04| ↦ tensor<u16, [2]> через be` prints `[258, 772]` where `через le` prints `[513, 1027]`.
- Complex tensor byte codecs: `lista<b8> ↔ tensor<complex<T>, S> через le|be` (la `complexus<T>`) encode `[re, im]` in row-major order, with byte order applied per component. A byte-aligned component and an explicit endian hint are required (`SEM016 complex_endian_width_unsupported` / `complex_endian_hint_required`); decode requires exactly `product(S) · 2 · sizeof(T)` bytes, with a recoverable run-time length failure. MIR runner and CLIF implement this; other targets decline.
- `lista<bN> ↦ lista<E>` / `lista<E> ↦ lista<bN>` — bulk conversion between a raw-bits list and a numeric list (a `через le` / `через be` clause exactly when the bit width changes, and never when it stays the same). A multi-byte same-width conversion (`lista<b16> ↦ lista<u16>`, `lista<b32> ↦ lista<u32>`, the signed twins, and back) takes no clause, and a clause written on one is `SEM016` `bits_via_clause_not_allowed`: no bytes are regrouped, so a byte order would mislead. On 8-bit elements (`lista<b8>` against `lista<b8>`, `lista<u8>` or `lista<i8>`) a lone `через le` or `через be` is an optional no-op, since one byte read in either order is the same byte; scalar `bN ↔ E` conversions refuse the clause at every width. A width change (`lista<b8> ↦ lista<u16>`, `lista<u16> ↦ lista<b8>`, `lista<b8> ↦ lista<b16>`, `lista<b8> ↦ lista<f32>`) requires the clause (`SEM016` `bits_via_clause_required`): each source element is written as width/8 bytes in the byte order of the clause and the byte stream is regrouped at the target width, so `lista<b8> ↦ lista<u16> через le` of `[1, 2, 3, 4]` is `[513, 1027]` and `через be` is `[258, 772]`. A byte total that is not a whole number of target elements is a recoverable run-time error (message "bits list length mismatch"). Shipped on the checker and the MIR runner; every emitter refuses the width-changing form by name. The `lista<b8> ↦ tensor<E, [shape]>` row above follows the same rule (an optional no-op clause on an 8-bit element).
- `через Bits` — **retired**. A bit pattern is a `bN` value (`b8`, `b16`, `b32`, `b64`), and the one rule is: from a number, `↦` converts the value; from bits, `↦` to a same-width type reads those bits as that type. A float to its pattern is `x ↦ b32` (b16 for f16 and bf16, b64 for f64); a pattern to a float is `p ↦ f32`; a number that holds a pattern says so in one step, `u16 ↦ b16 ↦ f16`. `n ↦ f32` on a `u32` stays the value conversion. Every `через Bits` spelling is `SEM016` (`conversio_via_bits_retired`), whose help names the `↦ bN` replacement.
- `W ↦ lista<b8, [N]> через be` / `… ↦ lista<b8, [N]> через le` — shipped on the checker, the MIR runner and Rust, for a sized numeric source `W` (`i16` / `u16` / `i32` / `u32` / `i64` / `u64` / `f32` / `f64`) and a target `lista<b8, [N]>` whose `N` equals the source element's byte width. The `через le` / `через be` hint is required: no hint, or any other hint, is `SEM016` `numeric_to_octeti_unspecified`, and a wrong `N` is `SEM016` `octeti_endian_width_mismatch`. The row cannot fail — no recovery channel, no `⊥` — and it is bit-exact: two's-complement integers and IEEE-754 bits, so NaN payloads and `-0.0` survive the round trip. An unsized `int` source, an 8-bit source (write `x ↦ b8`, with no clause; there is no `lista<b8, [1]>` row) and an unsized `lista<b8>` target keep `numeric_to_octeti_unspecified`. Go declines the row by name (`go_scalar_octeti_conversio_unsupported`), and the other targets refuse bounded `lista<b8, [N]>`. Register targets take the clause today: `v ↦ lista<b8, [16]> через le`, `corpus[0 ‥ 16] ↦ vector<u32, [4]> через be`.
- `'A' ↦ u32 через code` — shipped; the code point as a `u32` (`u32` holds every code point, as Rust's `char as u32`); the source must be `littera`. `65 ↦ littera через code` — shipped; builds the character for that code point, failing above U+10FFFF and on a surrogate. `code` is a `через` hint like `hex`/`le`; any other hint on these targets, or a source/target type other than `littera`/`u32`, is `SEM016` (`code_hint_pair_mismatch`).
- `n ↦ textus` / `n ↦ ascii` / `n ↦ littera` — a number's digits: `7 ↦ textus` = `"7"`, `7 ↦ ascii` = `"7"`, `7 ↦ littera` = `'7'`; `littera` fails outside 0–9 (`42 ↦ littera` fails, two letters).
- `littera ↦ numerus` — parses the digit, failing otherwise (as `"22" ↦ numerus` parses).
- `littera ↦ textus` — the one-letter string; never fails.
- `textus ↦ littera` — the only letter; fails unless the text is exactly one letter.
- `lista<b8> ↦ textus` — UTF-8 decode; can fail. `lista<b8> ↦ ascii` — checks every byte is below 128, same bytes; can fail. `lista<b8>[i ‥ i+1] ↦ ascii` — one byte through a window (mirrors `lista<b8>[lo ‥ hi] ↦ W через be`).

Explicit integer narrowing is magnitude-checked on every backend:
`n ↦ u8` converts a value that fits unchanged, and a value out of the
target's range fails — it never wraps and never relabels. The failure takes the
error channel, or the `⊥` default when one is written. Into `циклический<W>` and
`saturatus<W>` targets `↦` reduces or clamps and cannot fail. Use `циклический<W>`
for wrapping arithmetic.

**Value clamping (`⊔` / `⊓`, `range.clamp(x)`).** `↦` converts to a target type only. Inline numeric and shaped clamping uses chained lattice extrema `x ⊔ lo ⊓ hi`, and stored-range clamping uses `range.clamp(x)` (`(lo ‥ hi).clamp(x)` for a half-open bound, `(lo … hi).clamp(x)` for a closed bound, and `wide.clamp(target)` for range-to-range clamping). Range-to-collection materialization (`lo ‥ hi ↦ lista<T>`, `lo ‥ hi ↦ tensor<T, [N]>`) stays a conversion on `↦`.

**Default channel (`⊥`):** `⊥` (U+22A5 UP TACK) supplies a value when a
conversion or a failable call fails: `константа numerus n ← "abc" ↦ numerus ⊥ 0`,
or `константа numerus n ← risum() ⊥ 0` when `risum` is failable. On a
conversion it is written immediately after the conversio target (`↦ T ⊥
default`) or after the value of a `↤` assignment; on a call it is written
immediately after the complete call chain (`f(x).m() ⊥ default`).

- `⊥` catches only the `⇥` error channel. It never catches `паника` or traps
  (for example integer overflow).
- The default is evaluated only on failure.
- The default must type-check as the success type `T`.
- One expression either propagates (`⇥ E`) or defaults (`⊥ v`), never both;
  `⊥ v ⇥ …` is rejected.
- `⊥` binds looser than `↦ T`: `x ↦ numerus ⊥ 0` is `(x ↦ numerus) ⊥ 0`. The
  unparenthesized default is a unary-precedence expression; parenthesize
  arithmetic, coalescing, ternary, or assignment defaults.
- `⊥` is legal on a conversion (`↦ T`, `↤`) or on a call whose last
  postfix step is a call suffix (X3): `f() ⊥ 0`, `f() ⊥ 0 + 1` parses as
  `(f() ⊥ 0) + 1` — the default binds at the same postfix tier as the
  call. After any other expression — a bare identifier, a member or
  index access, a cast (`∷`), or a second `⊥` on the same expression
  (`f() ⊥ 0 ⊥ 1`) — it is rejected (`default_requires_failable`); `⊥` is
  not a general postfix operator.
- `⊥` is an operator between a failable expression and a value. It is not the
  type-theory "never" type (that is `numquam`).
- The glyph is the same in every locale. The look-alike `⟂` (U+27C2) is
  rejected with a "did you mean `⊥`?" hint.

`⇥` only ever names an error type. The retired inline recovery `↦ T ⇥ value`
(and `↤ … ⇥ value`) is rejected with a migration diagnostic pointing at `⊥`.

Using `либо` as a conversio default is rejected with a migration diagnostic. `либо` is local nullable elimination only (`x либо y`, parameter defaults) — not logical `или`. A parenthesized conversio result may still combine with `либо` as ordinary defaulting.

### Call and Member Access

A `call_expr` may continue with the zero-argument `transpose_suffix` `⊺`
(U+22BA) after its ordinary primary/member/index chain. This is postfix
source sugar, not a method spelling: semantic analysis applies the rank-2-only
law and lowers the admitted form through the existing `transpose`/
`Transpose` plan entry. `a ⋅ b ⊺ ∇ [x]` is settled as `(a ⋅ b ⊺) ∇ [x]`.

### String And Template Literals

Faber uses **delimiter semantics**: each quote form means a different source shape.
They are not interchangeable synonyms.

| Form | Type | Role |
| --- | --- | --- |
| `'...'` | `ascii` | fixed machine tokens; no `§`; no `(...)` |
| `"..."` | `textus` | short Unicode line strings; `(...)` renders |
| `«...»` | `textus` | block/multiline Unicode; `(...)` renders |
| `` `...` `` | `forma` | captured templates; `(...)` captures |
| `{ ... }` | `json` | compile-time object-rooted JSON document (`:` inside) |
| `\|...\|` | `lista<b8>` | compile-time hex bytes |
| `"..." ↦ regex` | `regex` | compiled pattern from dynamic text (conversion) |
| `regex /.../` | `regex` | inline raw pattern literal (locale regex type word) |
| `_ /.../` | `regex` | inferred inline raw pattern literal |
| `[ ... ]` | `lista<T>` | Faber list (not JSON array, not bytes) |

`§` (U+00A7) is a template hole in Unicode forms (`"`, `«`, `` ` ``).
§{label} names a hole with an identifier label; the label may repeat within
its template (see the hole rules below) and may use a keyword spelling under
the contextual law. Named holes are not available in `ascii` literals, where
`§` remains forbidden.

Hole rules (P1-P5):

- **P1, numbered holes select.** A numbered hole `§N` means argument N; the
  same number may appear any number of times and one value serves all of
  them. A template needs max(N)+1 values, so the count of holes does not
  matter, and a value past the highest number is
  `template_application_arity_mismatch`.
- **P2, no gaps.** Every number below the highest must be read by some hole.
  `"§0 and §2"` leaves argument 1 unread and is `template_hole_index_gap`,
  whether or not the value count happens to match.
- **P3, forma follows.** A backtick `forma` template obeys the same rules; its
  parameter list holds one entry per distinct position.
- **P4, a label is one position.** A repeated label reads the position its
  first occurrence was assigned, takes one value, and consumes no extra
  position (see Format-Template Application). The argument is evaluated once, however many
  holes read it.
- **P5, mixing warns.** Plain holes (an unnumbered `§`, named or not) count
  from 0 in their own order and ignore numbered holes, so `"§0 and §"("a")` is `a and a` and
  `"§ § §0"("a", "b")` is `a b a`. A literal that holds both kinds is the
  warning `WARN035` (`mixed_plain_numbered_template_holes`); it names the
  argument each plain hole reads and suggests numbering every hole. The
  numbering itself does not change.

Plain `§` holes stay positional, one value each.

**Rendered templates** (`textus`): `"..."(...)` and `«...»(...)` lower to
`формат("...", args...)`.

**Captured templates** (`forma`): `` `...`(args) `` captures template text and
parameters without rendering. Safe for bound SQL/URL payloads; do not use
`«...»(...)` for that job.

Block `textus` uses guillemets `«...»`. The heavy quotation-mark
pair is retired (too visually close to `"` in many fonts).

#### Escapes

Every literal form accepts exactly these escapes after a backslash, and
anything else is a compile error:

| Form | Own-delimiter escape | Shared escapes |
| --- | --- | --- |
| `"..."` | `\"` | `\\`, `\n`, `\t`, `\r`, `\u{H…}` |
| `«...»` | `\»` | `\\`, `\n`, `\t`, `\r`, `\u{H…}` |
| `` `...` `` | `` \` `` | `\\`, `\n`, `\t`, `\r`, `\u{H…}` |
| `'...'` | `\'` | `\\`, `\n`, `\t`, `\r`, `\u{H…}` (`≤ 7F`) |

`\u{H…}` is 1–6 hex digits naming a Unicode scalar; inside `'...'` it is
limited to `7F`. Anything else after a backslash is a compile error (LEX003
`unknown_escape` for `"..."`, `«...»` and backtick forms, SEM011
`ascii_literal_invalid_escape` for `'...'`). A literal escapes its own
delimiter and not another literal's; `\0` and `\xHH` do not exist (`\u{0}`
writes NUL). A regex pattern in `"..."` doubles its backslashes
(`"\\d+" ↦ regex`).

Implementation status (2026-10-11):

- Shipped: `"..."`, `«...»` block `textus`, `'...'` → `ascii`, `` `...` `` → `forma`, `|...|` → `lista<b8>`, `{ ... }` → `json`, text/ascii `↦ regex`, and the inline regex literals `regex /.../` and `_ /.../`.

Inline block example:

```fab
sit _ tag ← «inline»
```

Multiline block example (newline after opening `«`):

```fab
sit _ blob ← «
    select id, email
    from accounts
»
```

Captured template example:

```fab
sit _ q ← `select * from accounts where id = §`(accountId)
```

Octeti hex literal example:

```fab
sit _ sig ← |de ad be ef|
sit _ hello ← |48 65 6c 6c 6f|
```

### Format-Template Application

String literal call syntax is the canonical source form for format-template application:

```fab
"§{greet} world"(greet: "salve")
"status: § (§)"(sample_status(), "ok")
"status: §1 (§0)"("ok", sample_status())
# Renders "her, her, her, and me".
"§0, §0, §0, and §1"("her", "me")
```

The position law counts named and anonymous holes together in order of
appearance: "§{greet} §" = `[greet: 0, anonymous: 1]`. Named labels are
erased at lowering, so "§{greet} world"(greet: "salve") lowers identically
to the positional form `"§ world"("salve")` and its canonical
`формат("§ world", "salve")` form.

The hole rules P1-P5 (stated with the template literal forms above) in use:

```fab
# P1: one value serves every occurrence of a number; renders "her, her, her, and me".
"§0, §0, §0, and §1"("her", "me")
# P2: rejected, template_hole_index_gap (argument 1 is never read).
"§0 and §2"("a", "b", "c")
# P4: a repeated label is one position and one value; renders "x and x".
"§{n} and §{n}"(n: "x")
# P5: accepted with WARN035; the plain hole reads argument 0, so this renders "a and a".
"§0 and §"("a")
```

This lowers to the compiler's `формат("...", args...)` form. Use the string-template form in ordinary source; reserve `формат(...)` for explicit desugaring examples and compiler-facing documentation.

For `textus`, bracket indexing is Unicode-scalar based:

```fab
# Produces "§".
"Salve, §!"[7]
# Produces "hello".
"hello world"[0 ‥ 5]
# Produces "hello world".
"hello world"[0 … 10]
# Produces "ace".
"abcdef"[0 ‥ 6 per 2]
```

Text slices accept the full range form, including `шаг`.

For `lista<T>`, bracket indexing is a single element or an exclusive window.
A single-element index must be one integer. A window `xs[lo ‥ hi]` takes the full
range form (`‥`, `…`, and `шаг`), and the window is a **new list of the same
elements**: the copy is shallow, so reference-type elements are shared and
`копия` is not read as deep. The range must lie fully inside `0 ‥ length` and run
forward; otherwise the run dies. An empty window at a valid position
(`xs[0 ‥ 0]`, `xs[n ‥ n]`) is `[]`.

```fab
# Element at position i.
xs[i]
# Write element at position i.
xs[i] ← v
# Exclusive window → a new lista<T>. Fully in bounds or the run dies.
xs[lo ‥ hi]
```

The copy-out methods report on the error channel instead of trimming:
`xs.sectio(start, end)` (en `slice`) and `xs.первый(n)` (en `take`) are failable
(`⇥`; a `⊥` default or a handler takes the fault), and the fault carries the
requested bounds or count and the list length as data.

Lista bracket access is **plain**, not nullable: it returns the bare element
`T` and traps on out-of-bounds. A `tensor` bracket read is plain in the same
way. For nullable list access, use `xs.accipe(i) → T ∪ nihil` with `либо`.

For `tensor<T, Figura>`, a bracket read returns the bare element `T` and traps
on a bad index, like a list index; a literal index that is provably out of
range is a compile error. Bracket indexing is sugar over the tensor intrinsic
surface (the nullable read is the `accipe` method, not the bracket):

```fab
# trapping vector.accipe([id])
vector[id]
# vector.ponde([id], v)
vector[id] ← v
# trapping grid.accipe([r, c])
grid[[r, c]]
# grid.ponde([r, c], v)
grid[[r, c]] ← v
```

Element reads return `T` (no `либо` is needed); use the `accipe` method for a nullable
read. Rank-1 tensors accept scalar integer
indices that fit the tensor `i64` runtime boundary (`u64` is rejected).
Rank-N element access uses a list-shaped index expression such as `[[r, c]]`
or a bound `lista<integer>` value. `grid[r, c]` is not syntax; `memberSuffix`
still contains exactly one `expression` between brackets.

**Leading-axis tensor windows.** A scalar integer read of `tensor<T, [d0, d1, …]>`
yields a zero-copy `tensor<T, [d1, …]>` view, preserving symbolic extents.
Literal out-of-bounds indices are still `E1167`. Matrices and ordinary `←`
writes are unchanged. A view cannot escape and freezes its root until last
use (`SEM052`/`SEM053`). MIR refuses unsupported window values (`E1848`)
and destinations (`E1849`); Rust emits neither an element read nor a temporary write.

For a `lista<b8>` byte string, bracket indexing is a byte or an exclusive window:

```fab
# One byte → b8. O(1). Traps on out-of-bounds.
buf[i]
# Exclusive window → lista<b8>. Fully in bounds or fail (no short slice, no pad).
buf[lo ‥ hi]
```

The index must be an integer or a range. A compile-time-provable out-of-range
index on a `|...|` literal (`|ссылка вызов be ef|[0 ‥ 5]`) is a structured reject.
Runtime out-of-bounds traps — the same trapping model as
lista bracket access, not textus short-slice. A lista `[lo ‥ hi]` is a live window
(a new list of the same elements), fully in bounds or the run dies.

A `lista<b8>` is the endian host. Parse byte windows on the buffer
(`buf[lo ‥ hi] ↦ W через be|le`). Cross to a numeric list once, for element work,
via `lista<b8> ↦ lista<u8>` (representation change only; other element
types fail closed). The reverse `lista<u8> ↦ lista<b8>` is live. Do not
detour through `valor`. Lists stay for element work, not endian windows.
Decode a whole buffer at once with `lista<b8> ↦ tensor<E, [shape]> через le|be`
(see Runtime conversion), not element by element through a list.

### Primary Expressions

Non-finite literals are contextual floating-point values: `∞` is positive
infinity and `NaN` is NaN. `NaN` is spelled identically in every locale pack
(former spellings `nonnumerus`, lowercase `nan`, and localized forms are retired
in value position with `E1819`); it is claimed only in the literal slot, so a
following `(` keeps an ordinary `NaN(...)` call and a locally bound name keeps
its binding. Their width follows a surrounding `f16`, `bf16`, `f32`, or `f64`
context when present; bare `вещественное` remains unsized, and neither form has a
width suffix. A leading `-` is supplied by `unary_expr`, so `-∞` is unary
negation of `∞`, not a separate token. A `numerus` context, `inf` included,
rejects both forms (fail-closed); neither maps to an integer.

**Capture boundary (`перехвати`):** `перехвати { … }` (en `trap`) is an expression
that runs its block and reifies the error channel into a value. The block's
trailing expression is the success value `R`; the error type `T` is the error
type, or the union of error types, that can escape the body (failable calls
and `брось` payloads). The result is `trapped<R, T>`, a built-in discriminated
union with two variants: `returned`, whose field `value` holds `R`, and
`thrown`, whose field `error` holds `T`. It is read with an ordinary
`сопоставь` (en `match`); `R` and `T` are separate slots, so a `string`
success with a `string` error is legal, and the earlier bare-union result form
is gone. `поймай` (en `catch`) is unchanged and binds the payload. `перехвати` claims its spelling only in expression-primary position
directly followed by `{`, so `перехвати(…)` calls and bare identifier uses keep
their ordinary meaning. No `поймай` clause, `пока` tail, or early-success form
attaches to it — those belong to `делай`.

`vacua` is a contextual empty-collection marker (identifier form, not a reserved keyword).
Use it with an explicit declared type: `константа lista<numerus> xs ← vacua`, `константа tensor<f32, []> t ← vacua`, or `константа tf32[2, 3] z ← vacua` (the typed zero `tf32[2, 3] {}`).


`STRING` includes short strings delimited by `"` and block strings delimited by
`«` and `»`. `'...'` (`ascii`) and backtick
`` `...` `` (`forma`) are separate literal forms (see String And Template
Literals above).

A bare `{ ... }` now produces an object-rooted JSON document of type `json`:
`{ "name": "Alice", "age": 30, "active": true }`. Keys are quoted JSON strings
separated by `:`; values are JSON constants only. Duplicate keys are an error
(second occurrence). Ascribing to `tabula<K,V>` lowers a real constant map.
Use `↦ valor` for explicit widening to the broad dynamic carrier. Genus/variant
construction `Type { field ← expr }` uses the Faber construction-field grammar.
Construction literals do not spread: `раскрой` is not a field initializer
(`Genus { раскрой other }` is rejected). `раскрой` stays for list literals and
call arguments. Copy-with-changes uses `Genus { … } из source`, and labelled records take the same source suffix.

- Ratio construction uses `ratioType '{' fieldInit (',' fieldInit)* '}'` through `typedConstructor`; every field initializer is named, and the resulting fields remain accessible only by label.

### Special Expressions


`thread ordered` (la `filum ordered`) fixes reduction or scan order at any kernel tier, without binding a name, disabling term contraction, or imposing run-wide determinism. Plain loops lack a combine and cannot use it; `ordered` is otherwise an ordinary identifier.

`свертка через <op> из source [при [coords]] [на key | на [key, …]] ([поток lane] (константа | изменяемый) x { верни term })?` is the general reduction form. The source is one operand, a parenthesized expression, or a range with operand bounds. A following operator applies to the result: `свертка через сумма из xs + 1` is `(свертка через сумма из xs) + 1`; a compound source needs parentheses, as in `свертка через сумма из (a ⊙ b)`. A reduction ends after its body, or its source and clauses if bodyless; then source elements are terms. Reductions have no `coalesce` (`либо`) fallback clause. Grouped `макс` / `мин` (by coordinates or data) has optional cells `tensor<T ∪ nihil, [B]>`: empty buckets are nihil; `либо каждый v` fills them in the same pass (ruling 2026-11-16). A destination that cannot hold nihil without that fill is `reducta_group_cells_may_be_empty`. A grouped `аргмакс` / `аргмин` over one source axis returns one index per bucket, `tensor<numerus ∪ nihil, [B]>`; ties keep the lowest source index, and empty buckets are nihil unless `либо каждый v` fills them in the same pass. Multi-axis grouped arg-extrema remain refused by name. Over a source not proven non-empty an extremum is optional; a following `либо v` is the ordinary operator on that result, and `v` is used only for an empty source (ruling 2026-11-12): `свертка через макс из xs либо 0.0`. `через` is mandatory and selects exactly one of `сумма`, `произведение`, `макс`, `мин`, `аргмакс`, `аргмин`, `все`, `любой`, `счет`, or `первый`. Operators use their locale pack method spelling, or keyword spelling if no method row exists. The word is claimed only after `через`; elsewhere it remains an identifier. List folds such as `xs.свертка(f)` (en `xs.reduce(f)`) are unchanged.

A head may join several sources in lockstep with `with` (la `cum`): `reduce через sum from a with b let x with y { return x * y }` walks both sources together and binds one name per source. `with` directly after a source joins another source; other operators apply to the reduction's result. The old `and` (la `et`) join is retired and reported as `E0194:lockstep_and_retired`. Parenthesize a reduction result before boolean conjunction: `(reduce через all from flags) and ready`. A lockstep head requires a body and exactly one binder per source (`reducta_lockstep_requires_body`, `reducta_lockstep_binder_arity`); the binder count is checked against the source count, so one source with several binders is refused the same way. Written ranges parse in a lockstep reduction head; lockstep with `шаг` is refused (`reducta_lockstep_group_refused`) and rank-2 lockstep tensor paths admit `thread lane`. A comma clause in a reduce head is refused (`reducta_comma_clause`). Tensor/matrix lockstep heads desugar on compiling routes. Remaining heads are refused by name (`SEM008:reducta_lockstep_unsupported`), except on Haskell when all sources are ranges, with a binding and body and no coordinates, grouping or `thread`, on C when a range leads or joins the head, with at most the shared walk coordinate and no grouping, `thread` or custom identity, over one of `sum`, `product`, `count`, `all`, `any`, `max`, `min` or `first` (the emitter further rejects Magnus (`inf`) range carriers and requires integer elements for list or tensor companions; qualification alone does not guarantee emission), and on COBOL when all sources are plain integer ranges, with a binding, one binder per source, a single-term body, no coordinates, grouping, `thread`, filter or mutable binder, and a supported operator and result cells: `sum`, `product`, `count`, `all`, `any`, `max`, `min` or `first` over integer cells (`bivalens` for `all`/`any`; optional trapping integer cells for `max`/`min`/`first`, which take no `coalesce` (`либо`) identity).

Carried-state reduction is a separate form: `reduce from xs at [i] carry initial as total let item { … }` (la `reducta ex xs apud [i] fer initial ut total sit item { … }`). It folds each iterated value into the preceding accumulator, starting with `initial`; clause modes, lockstep `with` (`с`), nested comma clauses, range modes, and coordinate names follow the `for` head, and binders must mirror the source grouping. Written binders open with `let` or `mut` (`пусть` or `изменяемый`); omitting the binder series entirely discards all source values, and `?` discards a single slot. `шаг` and `thread` are refused (`reducta_carry_group_refused`, `reducta_carry_filum_refused`); an unparenthesized trailing `coalesce` is also refused, while a parenthesized carried reduction may be coalesced. `stop` (la `siste`) is a statement only at a statement boundary inside the carried body, including an `тогда` body; elsewhere both words remain ordinary names. A carried record field whose type is an unbounded list or a list range without an upper bound is refused with `E1835` (`reducta_carry_unbounded_trace`); use a finite maximum for a trace field.

Sources are shaped tensors, matrices, or written ranges; lists keep their methods. `при [coords]` optionally binds one integer per axis. A binder followed by a block or `∴` claims a body, not a following declaration such as `константа numerus x ← 1`. Bodies must be pure and yield one `верни` term per element. Written-range `счет` requires a body unless the range has an implied zero start (`reducta_range_source_requires_body`). `поток lane` requires a body and kernel context; only sum is implemented, other operators fail closed by name. Without `поток`, iteration is sequential: row-major for shaped sources, iteration order for ranges. Width policies apply at stores or conversions, not inside a reduction expression.

| Operators | Term | Result | Empty source |
| --- | --- | --- | --- |
| `сумма` | numeric scalar | integer terms use the signed or unsigned 64-bit cap by the range rule outside device functions; otherwise the term type | identity `0` |
| `произведение` | numeric scalar | term type | identity `1` |
| `макс`, `мин` | numeric scalar | `T` when statically non-empty; otherwise `T ∪ nihil` | `nihil` |
| `аргмакс`, `аргмин` | numeric scalar | rank-one coordinate `numerus`; higher-rank `кортеж<numerus, …>` with one coordinate per axis; `∪ nihil` unless statically non-empty | `nihil` |
| `все`, `любой` | `bivalens` | `bivalens` | `истина`, `ложь` |
| `счет` | `bivalens` | `numerus`, the number of true terms | `0` |
| `первый` | `bivalens` predicate, required body | the first element whose predicate holds: `T ∪ nihil`, always optional | `nihil` |

`первый` (en `first`) takes a required body that is the predicate over the element and yields the first element in row-major order for which it holds, or `nihil` for an empty source or no match. Evaluation is total: the predicate runs on every element, including those after the first match, and a predicate error is never turned into `nihil`. It takes no `на` group (`reducta_group_op_unsupported`) and no fallback clause, and a written range is also admitted, with its binder as the selected member; first-match over lists is not a reduction source. A written-range `первый` requires a body (`reducta_range_source_requires_body`). `первый` is the one reduction operator whose result is always optional, even over a statically non-empty source. On `@ радикс lane "air"` it is admitted over a statically bounded source only (`reducta_first_unbounded_source`), forward-only: it never becomes an AIR tensor op, so reverse AD stays closed.

**List predicate methods.** `xs.all(pred)`, `xs.any(pred)` and `xs.find(pred)` (la `omnia`, `любой`, `reperta`) are list methods that take a closure, not reduction operators. They evaluate the predicate left to right in list order, once per element, and stop at the first decisive element: the first false for `all`, the first true for `any`, the first true for `find`. No element after the decisive one is visited, so a predicate side effect or error after it never runs; this is the opposite of the tensor `reduce через first`, which runs the predicate on every element. `all` is `true` and `any` is `false` for an empty list. `find` returns `T ∪ none` (la `T ∪ nihil`): the first element for which the predicate holds, or `none` when no element matches or the list is empty. The result stays optional even for a bounded list whose minimum size is at least one, because a match is not guaranteed. `xs.first()` (la `primus`) is unchanged, and `find` on a regex (la `inventa`) is a different method found by the receiver type.

**List search and insertion index.** `xs.bisect(value)` (la `biseca`) returns the insertion index that keeps a sorted list ordered: the first position whose element is not less than `value` (lower bound). `xs.bisect<через upper>(value)` (la `biseca<via superior>`) returns the first position whose element is greater than `value` (upper bound). Both return a non-negative `int`, including `0` for a value below every element and the list length for a value above every element, and both leave the receiver unchanged. The direction word is `inferior` by default and `superior` for the upper bound; the receiver and the value are each evaluated once, and the element type must be orderable (the same contract as sorting, `E1064` otherwise). `xs.position(pred)` (la `positio`) is the index twin of `find`: it evaluates the predicate left to right once per element, stops at the first true, and returns that index as `int ∪ none` (la `numerus ∪ nihil`), or `none` on no match or an empty list. Both methods run on the MIR runner and the Rust emitter.

**Checked list mutation.** `xs.insert(i, value)` (la `insere`) inserts into a mutable list at `0 ≤ i ≤ length`; `xs.swap(i, j)` (la `commuta`) exchanges two elements at `0 ≤ i, j < length`. A bad method index reports through the error channel and leaves the list unchanged. Receiver access is evaluated first, then arguments once from left to right; insertion evaluates its value even if its index is invalid. Bounded and maximum-capacity carriers remain refused. Rust and host MIR support unbounded list places rooted in a local with list/map-index or field projections and asserted local receivers. Other receiver shapes, some inserted-value conversions, and bounded carriers remain not yet supported.

**Sized tensor window.** `t.slice<size N>(off)` (la `t.sectio<magnitudo N>(off)`)
borrows `tensor<T, [N, d1, …]>` from shape `[d0, d1, …]` at integer offset
`off` on the leading axis, trapping on bounds failure. The size is literal or forwarded (`E1254` for runtime, `E1255` if
missing). The receiver needs a resolved nonempty shape, possibly symbolic
(`E1846`). Only MIR/Cranelift admits this syntax (`E1847` elsewhere); lowering
is not implemented. The two-argument slice is unchanged.

**Sized byte view.** `raw.slice<size N>(off)` (la `raw.sectio<magnitudo N>(off)`) on a `lista<b8>` receiver is a checked, read-only, source-bound zero-copy view of exactly `N` bytes starting at `off`. `N` must be a literal or a forwarded `size` parameter; a run-time size is refused (`SEM011` `slice_view_size_not_static`), a missing size is `SEM011` `slice_view_size_required`, and a non-byte receiver is `SEM011` `slice_view_requires_byte_list`. The result is a read-only `ref list<b8, [N]>` view: writing or moving `raw` while the view is live is refused by the ordinary view-borrow rules, and the view cannot escape its source. Failure is the `slice` alternate exit (`⇥` / `⊥`), with one overflow-safe bounds check `0 ≤ off ≤ len` and `N ≤ len - off`, where `len` is the receiver’s visible length. Nested views are checked against their parent’s visible length. A failure reports `slice_view_out_of_range off end len`, with `end` the saturating sum of `off` and `N`. The two-argument `slice(lo, hi)` / `sectio(lo, hi)` copy-out contract is unchanged. The Rust target emits a slice borrow of the receiver's bytes and the MIR/CLIF target uses a borrowed carrier over the same storage (no list allocation or copy); conversions compose directly, as in `raw.slice<size 4>(off) ↦ u32 через le`.

**List join.** `xs.extend(ys)` (la `extende`) appends every element of the list `ys` to `xs`, in `ys` order, in place, and yields nothing. `ys` is a list of the receiver's element type: a plain `lista<T>`, or a fixed-capacity or length-ranged list of `T`; a bounded byte buffer `lista<b8, [N]>` joins a `lista<b8>`, which is how per-element sized encodes (`x ↦ lista<b8, [4]> через le`) are chained into one byte string. The receiver changes, so it must be `mut`; the argument is only read, and its length is read once before the first element is appended, so `xs.extend(xs)` appends the original elements exactly once. The receiver must be a plain `lista<T>`: a bounded or length-ranged receiver is refused (`SEM011` `extend_requires_plain_list`), because a push past its capacity is the `appende` failure that reports on `⇥`. Inside a loop over `xs`, `xs.extend(…)` is the same shape change as `xs.append(…)` (`loop_collection_shape_change`). The Swift and Python targets decline it by name.

For arg-extrema, ties choose the lowest coordinate in row-major order. A NaN never wins while a number participates; an all-NaN source keeps its first coordinate. Runner sum and product visit terms sequentially in row-major order. Device reassociation and its numeric tolerance belong to the device contract, not this grammar.

`на key` or `на [key, …]` groups terms into a new result tensor; it does not mutate the source or key tensor. A bare key is one key, while the bracketed form requires a non-empty expression list, with one key per axis of the result. One key (`на k` or `на [k]`) keeps the rank-one result `tensor<R, [K]>`; a bracketed list of N keys gives a result of rank N, `tensor<R, [K0, …, KN-1]>`, where `R` is the operator's result type. Each key is evaluated per element with the coordinates in scope and must be integral. The bucket extents come from the expected result type, so the key count must equal its rank (`reducta_group_rank_mismatch`), and a term lands in the row-major bucket its keys name. A multi-key list must be written as a literal `[k0, k1, …]` of plain keys: a key list held in a tensor or list value, an empty list, or a list with a spread element is refused (`reducta_group_keys_not_literal`). Inside the list a key is one scalar expression: `ka[i, j]` is `PARSE001` and `ka[i][j]` on a rank-two key tensor is `SEM011`, so read one rank-one key tensor per key, as in `на [rows[i], cols[i]]`. A key outside its own extent uses the existing tensor-write failure. Grouped `сумма`, `произведение`, `счет`, `все`, and `любой` have empty-bucket identities. Grouped `аргмакс` and `аргмин` return the winning source coordinate for each bucket; only one reduced source axis is admitted, so a result with multiple coordinates remains refused by name. The Rust, TypeScript, and Go targets emit the multi-key group and the MIR runner runs it; no other target is claimed for it here.

The axis sugar `t.сумма(ось n)` (en `t.sum(axis n)`) on a tensor of literal rank 2 to 8 is the grouped sum whose key list is the coordinates other than `n`, in order. `n` is a compile-time constant in `0..rank`, and the result is the receiver shape with axis `n` removed. `t.аргмакс(ось n)` and `t.аргмин(ось n)` use the same grouped coordinates and return the winning index along axis `n`, with optional cells for empty buckets; more than one reduced axis is refused.

`t.logsumexp(ось k)` has the same spelling in English and Latin. It takes an `f32` tensor of static shape and one compile-time integer axis `0 <= k < rank(t)`. It computes stable log-sum-exp over that axis and removes exactly that dimension, preserving the order of the others: `[2, 3, 4]` reduced on `ось 1` becomes `[2, 4]`. The reverse rule multiplies the upstream value for each reduced coordinate by the softmax over its original axis slice.

The old `сумма из`, `макс из`, and `мин из` forms (English `sum from`, `max from`, and `min from`) are retired. The parser reports `PARSE010` for them. Use `свертка через сумма`, `свертка через макс`, or `свертка через мин`; the operator words remain ordinary identifiers outside the `через` clause.

The tensor method `.mean()` is not a reduction operator and has no `через` form. It is sugar over the sum reduction: `t.mean()` is `t.сумма() / count`, where `count` is the element count of `t` (en `t.mean()` is `t.sum() / count`). The grouped form `t.mean(ось n)` is the grouped sum divided by the grouped count, elementwise. A mean is not a true reduction (two partial means do not combine; sums and counts do), so the reduction operator set stays the set of real reductions. An empty source is `0 / 0`, which follows the float rules and is not-a-number (NaN); it is not a no-value result and has no fallback.

`сортировка через <direction> (из | ссылка) source [(константа | изменяемый) x { верни key }]` is the sort expression (en `sort via asc from xs`). `через` is mandatory and selects `возрастание` or `убывание` (en `asc`, `desc`). `из` (en `from`) orders a list, a set, or a map's values; `ссылка` (en `ref`) orders a map's keys. The optional reduce-form body returns the key; otherwise source elements are keys. A selector may return a nonempty bracket tuple key, e.g. `верни [x.a, x.b]` (en `return [x.a, x.b]`); components recursively contain numbers, text, bools, or bracket tuples. Keys compare lexicographically; equal keys retain source order. Brackets mean tuples only in selector returns; ordinary lists remain lists and parenthesized comma tuples are not sort keys. Sort returns a new list without changing the source. `сортировка`, `возрастание`, and `убывание` are claimed only in their slots and remain ordinary identifiers elsewhere; the list method `.ordina()` (en `.sort()`) is unchanged. The checker reports `sort_source_unordered` for a source without natural order (e.g. a nested list without a key), `sort_source_not_collection` for a non-collection, `sort_ref_requires_map` for a list or set under `ссылка`/`ref`, `sort_tensor_unsupported` for a tensor, `sort_key_unordered` for an unordered key, and `sort_body_requires_redde` for a body without `верни`; a map under `ссылка`/`ref` yields its keys as `lista<K>`, a map or set under `из`/`from` its values; the list method `.sorted(key)` is retired (`sorted_key_retired`) in favour of this expression. It runs on the MIR runner and on the Rust, Go, TypeScript, Swift, LLVM, Wasm and Python emitters.

`формат` and `читай`/`строка` are builtin claims that resolve to a user binding
when the surface spelling is bound in scope (parameter, local, function, or any
in-scope definition); otherwise they are the builtin. The same binding-wins rule
applies to `формат`'s paren-claimed form and to the `vacua` empty-collection
marker: builtin claims are defaults, not reservations.

Parenthesized variant calls `Variant(...)` and `Union.Variant(...)` are rejected (`E1881`); construct variants with `вариант Variant { field ← value } ∷ Union` (en `variant`). Ordinary function calls are unaffected.

`вариант` variant construction accepts a qualified variant path
(`вариант pkg.Bonum { … }`), so an imported union's variants construct through
the import alias, and the `∷` cast is a full type annotation
(`∷ pkg.Exitus`) exactly as the general postfix ascription (uvf-u3). A `{` right after a `вариант` path always opens its field list (empty braces are legal), so a `вариант` condition or scrutinee cannot be directly followed by a block: `если вариант A { … }` is a parse error, and `если (вариант A) { … }` is the parenthesized form.

`∷` remains the general postfix ascription in `cast`. Rendered text templates
(`STRING '(' argumentList ')'`) and captured `forma` templates
(`BACKTICK_STRING '(' argumentList ')'`) use the ordinary call suffix.

The inline regex literal is the file locale's regex type word followed by a
slash-delimited raw body (`regex /pattern/`), or `_` followed by the body when
the expected slot supplies the type (`_ /pattern/`). A bare `/pattern/` is not
legal: the lexer opens a body only when the previous significant token is the
regex type word or `_`, so any other `/` in operand position stays the division
operator (or a parse error), and a binding named `regex` used as the left
operand of a division is written `(regex) / 2`. The body is raw to the next
unescaped `/` on the same line: `\/` writes a literal slash, Faber processes no
other backslash escape, an empty pattern (`//`) is rejected, and there are no
suffix flags (use the inline `(?i)` form). The literal types as `regex` and its
body is passed to the target's native regex engine unchecked: Faber defines no
pattern subset and performs no compile-time validation of the contents, exactly
as when a pattern was a plain `textus`. `"..." ↦ regex` (and `ascii ↦ regex`)
remains the compiled-pattern conversion for dynamic text, which fails at
runtime on a pattern the target engine rejects.

---

## Patterns


---

## Diagnostics


The scribe family (`печатай`/`отладь`/`предупреди`/`пиши` — en `print`/`debug`/`warn`/`write`)
claims the statement-initial position only when **not** immediately followed by
`(`. `печатай expr` is the output statement; a statement-initial `печатай(...)` is an
expression statement whose callee is the identifier `печатай` — a user function
call, never the intrinsic.

- `печатай` = neutral diagnostic note, `отладь` = debug/inspect, `предупреди` = warn
- Output channel per level, the same on every target: `печатай` (en `print`) and `пиши` (en `write`) write standard output; `отладь` (en `debug`) and `предупреди` (en `warn`) write standard error, so standard output carries only the program's normal output
- `пиши` is a diagnostic channel spelling; use current stdlib methods for real output

### Comments

Faber accepts line comments from `#` through the end of the line. A line-start
comment (after optional ASCII spaces or tabs) attaches forward as
`leading_trivia` to the next statement or declaration. An end-of-line comment
is also accepted after code only when the code on that same line completes a
statement or declaration, or ends at `{` opening a block. It attaches as
trailing trivia to the completed statement/declaration or to the block opener;
a comment after `}` belongs to the statement or declaration that closes the
block. A comment inside a multi-line unfinished expression, or after an
operator that leaves the expression unfinished, is refused with
`LEX007:inline_hash_after_code`: “# comments may end a line that ends a
statement or opens a block.”

Placement shorthand (comments are trivia, not grammar tokens):

```ebnf
line-comment = '#' *(non-newline)
inline-placement = line-start | complete-statement line-comment | block-opener line-comment
```

`#` inside string literals, `ascii` literals, `forma` templates, and other
delimited literals is **not** a comment.

---

## Entry Points


- `начало` declares the program entry point; adding `асинхронный` after any `аргументы`
  clause marks it asynchronous (`начало асинхронный { }`, `начало аргументы args асинхронный { }`).
- `аргументы` binds parsed command-line arguments; `асинхронный` marks the entry asynchronous;
  `выход` supplies the process exit expression. Their order is fixed by `entryHeader`:
  arguments, then async, then exit. An entry refuses `генератор` by name: it completes once
  rather than streaming.
- Raw entry arguments never include the program name, on every target: `args[0]` is the first argument the program was given.

Suite hooks order `все` before `асинхронный` (`подготовка все асинхронный { }`), and a hook refuses
`генератор` by name for the same reason: it completes once rather than streaming.

---

## Testing

`тест` modifiers include `откажет` (en `expect_failure`): the case passes when
its body produces a failure captured by the test runner, including a failed
assertion or a runtime fault/trap; it fails if the body completes cleanly. A
wall-clock timeout, step-budget exhaustion or blocked/capability outcome does
not satisfy `откажет`, because it does not establish that the body failed. With
`повтори N`, every run must satisfy `откажет`. The other modifiers are `пропусти`,
`предстоит`, `только`, `исключительно`, `метка`, `таймаут`, `замер`, `повтори`, and
`хрупкий`. `повтори N` runs the case N times and passes only if every run
satisfies the case's expectations; it does not retry until a pass. `хрупкий N`
is rejected by `фабер test` because flaky retries are not executed, so the case
body does not run. The counts of `таймаут`, `повтори` and `хрупкий` are
non-negative integer literals; a float is `test_modifier_integer`.

---

## CLI Framework

CLI metadata uses the ordinary reachable `annotation* statementCore` grammar.
The promoted `cli`, `imperium`, `optio`, and `operandus` families validate their
own named-field schemas after parsing.

Faber supports building CLI applications with automatic argument parsing and help generation.

### CLI Entry Point

```fab
@ cli "faber"
@ optio verbose longum "verbose" typus bivalens
incipit argumenta args {
    # CLI framework automatically parses arguments
}
```

### CLI Options and Arguments

```fab
@ imperium "deploy"
@ optio target brevis "t" longum "target" typus textus descriptio "Deployment target"
@ optio verbose brevis "v" longum "verbose" typus bivalens descriptio "Enable verbose output"
@ operandus textus file descriptio "File to deploy"
functio deploy() argumenta args {
    # Arguments automatically parsed and passed
}
```

---

## Capability Calls

Expression-form `вызов` is the only supported `вызов` surface. Legacy typed
`вызов "route" (args) → T { }` and statement-level stream blocks
`вызов 'route' { meus/tuus … }` are rejected at parse time.

The active `adExpr` production is defined under **Primary Expressions**. Its
ordinary postfix `conversio` materializes the resulting conversation handle.

- Route: `ASCII_STRING` (`'только:читай'`), not double-quoted `STRING`.
- Opener: optional single `expression` → Request `data` as `valor`.
- **Expression `вызов`**: blockless; evaluates to a `sermo` conversation handle.
  Use postfix `↦ T` (materialization), assign to `sermo`, or open live directional
  views: `s.meus<T>()` (outbound `da` / `fini`) and `s.tuus<T>()` (inbound
  `accipe` / `cursor` / `exhauri` / `fini`). Iterate inbound content frames with
  `s.tuus<T>().cursor()`, not direct `для из s.tuus<T>()`.
- **Removed (parse error):** legacy typed `вызов "route"` and block `meus`/`tuus` arms.
- Types: compiler-owned `scrinium`, `status`; opaque `sermo` conversation handle.
- English reader spellings: `sermo` is `channel`, `scrinium` is `frame`, and
  the views `meus<T>` / `tuus<T>` are `send<T>` / `receive<T>` (`s.send<T>()`,
  `s.receive<T>()`), and the view methods `fini` / `accipe` / `cursor` /
  `exhauri` are `finish` / `get` / `iterator` / `drain` (`da` keeps its
  spelling). An en file
  uses the English spellings only; the Latin ones are `unknown_method` there, and
  a `la` file uses the Latin ones only.
- `sermo ↦ T` materializes inbound frames into one value of type `T` using
  the type-directed collector for `T`.
- **`sermo<O, R>`.** A conversation carries its types: `O` is
  what the caller sends (the opener; `nihil` when the call sends none) and
  `R` is each item frame back. `sermo` (en `channel`) takes zero or exactly
  two type arguments — bare `sermo` means `sermo<valor, valor>`, the same
  rule as bare `numerus` meaning `i64` (any other argument count is
  `sermo_arity`). For a route served by a Faber `@ ответ` handler visible to the
  caller's module (its own handlers plus its imports), the compiler fills
  `O`/`R` from that handler's own signature — its one parameter (or `nihil`)
  and its item type; every other route (a host route, or a handler outside
  that visibility) keeps bare `sermo`. `s.tuus<T>()`, `s.meus<T>()`, and
  postfix `↦ T` are checked against, or infer, `O`/`R`. `sermo<O, R>` assigns
  to bare `sermo`; the reverse is an error. The type arguments are
  compile-time only — the wire is unchanged, and frames still carry loose
  data.

**Concurrency is conversations.** Concurrent work is an `вызов` conversation with
a route. There is no separate spawn, thread, or lock primitive family.
Handlers that share nothing and exchange only frames are free of data races by
construction.

Every `вызов` pays the conversation cost. It goes through the router with frames,
even when both ends are local; there is no hidden fast path. The light path is
an ordinary function call, and a swappable light path is a contract passed as a
parameter.

`вызов` is the effect boundary. Effects reach the outside world through `вызов`
conversations, which stay portable across backends.

`@ ответ` on a function is the compiler-owned serving half of `вызов`: it
lets Faber code answer a route. `@ ответ 'prefix:name'` (en `@ answer`;
the route expression itself stays en `call`) on a top-level,
non-generic, bodied `функция` serves that route. A pack that owns no
`ответ` row (Latin) keeps the route-opener spelling la `ad` in the
annotation slot instead.

- Routes are exact: `prefix:name` or `prefix/name`. Pattern routes are deferred.
- The annotation must be followed — directly, or after further stacked annotations — by a `функция`; before any other declaration it is a parse error (`answer_annotation_requires_functio`), and it is never a `класс` member, `объединение` field or `интерфейс` method annotation.
- The handler takes zero or one parameter; the one parameter is the opener
  value of the calling `вызов`.
- A handler serves one route. Reserved prefixes (such as `runtime:`) and
  builtin routes cannot be served.
- Routes form one program-wide static table built from every module in the
  program, including imported libraries. Two definitions of the same route are
  a compile error.
- Parsing, checking, and the route table exist today; serving is implemented
  on Rust, Go, TypeScript, and the MIR runner.

Web, HTTP, and framework routing stay libraries (see Annotations).

---

## Collection Operations

The former `диапазон` collection pipeline DSL is retired. Collection filtering,
slicing, and aggregation are expressed through ordinary
`textus`/`lista`/`tabula`/`copia` methods and closures instead of a
grammar-level query expression. `textus`, `numerus`, `вещественное`, `lista<T>`,
`tabula<K,V>`, and `copia<T>` are compiler-owned core types; their method
surfaces are not Norma declarations.

`первый` and `ultima` are ordinary method names, not transform keywords.

`ordina[<через возрастание | убывание>](key)` (en `.sort[<via asc | desc>](key)`)
sorts a `lista` in place by a key selector. The zero-argument forms
`ordina[<через возрастание | убывание>]()` and `сортировка[<через возрастание | убывание>]()`
(en `.sort()` / `.sorted()`) sort by the element's natural order; `сортировка`
returns a new list and leaves the receiver untouched. The direction policy
generic defaults to `возрастание` (en `asc`), accepts only the active pack's
direction words (no glyph sugar; invalid words report
`SEM011:ordina_policy_invalid`), and forwards through an enclosing `<через Dir>`
policy parameter whose domain is a subset of those direction words. These sorts
are **stable** in both directions, and coexist with the allocating
`сортировка через возрастание | убывание из xs` expression. The key selector's
result must be a number or `textus`; other key types are rejected.
`сортировка[<через ...>](key)` is retired (`SEM011:sorted_key_retired`); use the
keyed `сортировка через возрастание из xs пусть x { верни key }` expression for a copy.

List `argsort` / `topk`, each `<через asc | desc>`: argsort defaults asc, topk desc, both stable; topk yields values with source indices, clamps past the end, refuses negatives.

`из` is used for iteration (`для из items пусть x`) and imports (`импорт из "path"`).

### Iteration coordinates (`при`)

The optional `при` coordinate clause names the index a loop is walking. The
en reader spelling is "at": `для из grid при [r, c]` reads as iterating
`grid` at coordinates `[r, c]`.

- **`lista`**: one name binds the element's position
  (`для из items при [i] пусть v`).
- **`tabula`**: one name binds the entry's key
  (`для из m при [k] пусть v`); a composite-key
  `tabula<кортеж<K1, …, Kn>, V>` takes N names, one per part of the `кортеж`
  key, in declared part order.
- **Tensor / matrix**: as before — one name per axis, first name = outermost
  axis, and later names walk successively inner axes; arity must equal rank
  (fewer or more names is a structured reject).
- **No index surface, no `при`.** `copia`, cursors, generators, `textus`, and
  `sparsa` have no index to name; `при` on any of them is a structured
  reject (`itera_apud_requires_indexed_iterable`), not a silent no-op.
- **`при` requires `из`.** The coordinate clause is only valid on `для из`
  (element iteration); `для диапазон` range loops and `для ссылка` reject it.
- The coordinate names are immutable index bindings scoped to the loop body,
  distinct from the element binder that follows the clause.
- **`поток` directive/stores (FLD K2).** The `поток lane` or `поток group` directive
  follows `при` (optional) and precedes mutability; only there is it a
  clause, and it binds no name. Both directive words are exact spellings in
  every reader locale and remain ordinary identifiers elsewhere; any other
  word after `поток` is `thread_mode_unknown`. The parser and named refusals
  for `поток group` are not implemented yet. For `поток lane`, at
  depth one, stores may permute every bare lane binder exactly once
  (`o[[p, i]]` for `[i, p]`) if destination extents are identical size terms
  under that permutation. All other accesses use it. This proves a bijection;
  arithmetic, extra coordinates, mismatched extents and nested lane
  permutations remain refused. Existing own-row stores are unchanged.

**Composite-key index.** The same bracket-list shape indexes a
composite key outside a loop, too: on a `tabula<кортеж<K1, …, Kn>, V>`,
`m[[k1, …, kn]]` reads or writes the entry keyed by that `кортеж` — an
ordinary index expression, not a distinct production. A bracket list of the
wrong part count or part type falls through to the ordinary map-index
type-mismatch report.

**Hashable keys and elements.** A `tabula` key or `copia` element must
be hashable: no `вещественное` of any width (NaN breaks equality; ±0 hash apart on
some targets), no mutable collection (`lista`, `tabula`, `copia`, and the
other reference collections), no `valor`/`json`/`regex`. `кортеж`, `класс`,
and `объединение` keys/elements are hashable when every part is. A non-hashable
map key is `tabula_key_not_hashable`; a non-hashable set element is
`copia_element_not_hashable`. See Loops for map/set iteration order.

---

## Fac Block


- `делай { ... }` is the explicit `do` block and executes its body once.
- `делай { ... } пока condition` is the post-test loop form; postfix `пока` attaches only to `делай`, not arbitrary preceding blocks.
- `поймай` is an attachment shared by several structured forms, not a semantic mode owned by `делай`. A plain `делай` is often used when an otherwise unattached block needs a local handler: `делай { ... } поймай err { ... }`.
- After `делай`, at most one runtime modifier (`пакетно`, legacy `все`, `устройство`, or `пригодный`) and each discipline modifier (`чистый`, `неизменяемый`, `статический`; en `pure`, `readonly`, `static`) may appear in any order. Repeating a discipline or specifying a second runtime modifier is `E0363`. Re-emission orders the runtime word first, then `чистый неизменяемый статический`. `пакетно` and `все` defer recoverable kernel errors; the legacy spelling is preserved. The words are contextual.
- Disciplines accumulate monotonically in nested blocks. They apply to the body, not the trailing `пока` condition or the `поймай` handler. There is no `do free` or `static async`.
- `делай пригодный` grants device-eligibility permission during active execution of its body and synchronous callees. It retains regular `делай` fault timing and restores surrounding permission on exit. In a trailing-`пока` loop, only the body has this permission: the condition uses surrounding permission, and each iteration enters the body anew. Closure creation captures no permission; a closure body containing its own `делай пригодный` activates permission when executed.
- In runner/device execution, `делай пакетно { ... } поймай err { ... }` and legacy `делай все { ... } поймай err { ... }` defer per-call delivery of recoverable errors from dispatched failable kernels to that handled block's owning handler. A host read that synchronizes device data can deliver an error before block exit; generated checks and block/loop delivery points can also observe it. This is not universal fault capture: fatal device faults are not made catchable, and other executors do not use the runner's device-delivery markers.
- With a `пока` tail on either deferred-fault spelling, delivery occurs per iteration. Because the `поймай` on `делай пакетно` or `делай все` wraps the whole loop, a delivered error handled there exits that loop; a handler inside an outer `пока` loop can instead let the outer loop continue.
- `делай устройство { ... }` (en `do device`) is a checked device-resident region. Its defined model is the surface of a private kernel-of-kernels function called once under `делай пакетно` or `делай все` (gpu-reset rule 12.7: a kernel body may be split into sequential launches at whole-grid dependencies); V0 checks this model but does not synthesize that expansion. Inside the block the existing kernel legality applies to everything between launches: a host call is `nucleum_host_call`, a host effect `nucleum_host_effect`, a host-typed capture `nucleum_host_type`, a handler `nucleum_recovery`, and ordinary `пока` / `для диапазон` loops are unchanged. A `пока` loop condition inside the region may depend on device state: the CPU device admits this device-side control, while targets without it report `nucleum_loop_control_not_built`. Captures are classified by writes (a captured `изменяемый` scalar or genus is device state). The block's own `поймай` stays outside it and receives recoverable kernel errors through the handled-block delivery mechanism, which may observe them before block exit; a `пока` tail keeps host loop control with per-iteration delivery. These are refused by name: a nested `делай устройство` (`fac_machina_nested`), a `верни` / `прерви` / `продолжи` leaving the block (`nucleum_block_exit_crosses_boundary`), a direct `поток` loop or `свертка` outside any kernel call (`nucleum_region_lane_loop_not_built`), a tensor allocation inside (`nucleum_region_alloc_not_built`), and a condition, bound, scalar store or kernel scalar argument that reads a value computed on the device other than a `пока` condition (`nucleum_region_device_read_not_built`), or a device-dependent `пока` condition on a target without device-side loop control (`nucleum_loop_control_not_built`). `фабер check --device` prints each region's inputs, in-outs, launches per iteration and its host-sync count. In V0 the region is checked, not compiled differently: it lowers exactly as `делай все`, so every device route is unchanged.

---

## Admitted, Not Shipped

These are ruled or admitted for the language and are **not fully accepted by
the compiler today**. A production may appear in the grammar before its parser,
typing, and lowering work is complete; each row records that state.

| Construct | State |
| --------- | ----- |
| Superscript powers `x²`, `r⁻¹` | planned goal; the lexer rejects the superscript digits (`LEX004`) |
| Multi-subject `сопоставь` lowering | parses and is coverage-checked; lowered only by the Rust emitter |
| Run-time capacities for bounded strings and collections | target-dependent; consult the target capability matrix for support |

---

## Target Support

Target support is **not** part of the grammar — this file defines only the
language. For which grammar each compilation target lowers, and the runtime
policy around it, see:

- [`EBNF_MATRIX.md`](EBNF_MATRIX.md) — generated grammar×target lowerability matrix (the official rows).
- [Target matrix](https://faberlang.dev/en-US/toolchain/target-matrix.html) on the documentation site — runtime/contract policy (erase/warn/defer), pipeline routing, per-target contracts.

**Conditional compilation is package-granular.** A package's `фабер.toml`
declares its target or targets (`[build] target = "ts"`, or
`targets = ["rust", "ts"]`). There are no conditionals inside a package: no
`#if`, no in-body `cfg`, and no per-file target selection.

A multi-target package stays target-neutral. Its per-target parts live in the
per-target manifest sections (`[target.ts]`). Code that needs a genuinely
different implementation per target is split into separate packages, and the
consumer chooses one.

Feature flags (`@ feature`, `[features]`) belong to the visibility model and
are unchanged. `@ нестабильный` stays the marker for "not implemented on this target
yet"; on a top-level `функция` with no `TARGET` it marks a function that is not
implemented on any target, and the block may be left off.

There is no `unsafe`. Faber code is always checked. Code that must step
outside the checker is foreign code, written outside Faber.

---

## Critical Syntax Rules

1. **Type-first parameters**: `функция f(numerus x)` NOT `функция f(x: numerus)`
2. **Type-first declarations**: `константа textus name` NOT `константа name: textus`
3. **Iteration loops**: `для из/ссылка collection константа/изменяемый item { }` or `для диапазон range константа/изменяемый item { }` (verb-first, source, then binding)
4. **Parentheses around conditions are valid but not idiomatic**: prefer `если x ≻ 0 { }` or `если flag ≡ истина { }` over `если (x ≻ 0) { }`
5. **Scribe-family keywords claim statement-initial position only when not followed by `(`** — `печатай x` is the output statement; a statement-initial `печатай(x)` is a call to the identifier `печатай`
