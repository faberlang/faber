//! Lookup table mapping typecheck `(SemanticErrorKind, issue)` pairs to central [`DiagnosticId`]s.
//!
//! Used during the Phase 4 transition while typecheck helpers still accept `&'static str`
//! issue keys. Phase 5/6 retires string issue keys once all diagnostics emit flat `[EWI]nnnn`.

use crate::SemanticErrorKind;
use radix_diagnostics::DiagnosticId;
use radix_types::numeric_width::WidthLowerIssue;

pub(super) fn resolve_typecheck_id(kind: SemanticErrorKind, issue: &str) -> DiagnosticId {
    let code = crate::semantic_spec(kind).code;
    match (code, issue) {
        ("SEM001", "math_word_shadowed") => DiagnosticId::MathWordShadowed,
        ("SEM001", "name_not_value") => DiagnosticId::NameNotValue,
        ("SEM001", "name_not_variant") => DiagnosticId::NameNotVariant,
        ("SEM001", "output_word_shadowed") => DiagnosticId::OutputWordShadowed,
        ("SEM001", "scribe_callee") => DiagnosticId::WriteCallee,
        ("SEM001", "test_section_module_private") => DiagnosticId::TestSectionModulePrivate,
        ("SEM001", "unknown_identifier") => DiagnosticId::UnknownIdentifier,
        ("SEM001", "unknown_record_field") => DiagnosticId::UnknownRecordField,
        ("SEM001", "unknown_variant") => DiagnosticId::UnknownVariant,
        ("SEM001", "unknown_variant_fields") => DiagnosticId::UnknownVariantFields,
        ("SEM001", "variant_ambiguous") => DiagnosticId::VariantAmbiguous,
        ("SEM002", "bounded_capacity_not_natural") => {
            DiagnosticId::ResolveBoundedCapacityNotNatural
        }
        ("SEM002", "figura_type_param_in_index") => DiagnosticId::ResolveShapeTypeParamInIndex,
        ("SEM002", "figura_unknown_index") => DiagnosticId::SemanticShapeUnknownIndex,
        ("SEM002", "file_interface_import_failed") => DiagnosticId::FileInterfaceImportFailed,
        ("SEM002", "invalid_precision_marker") => DiagnosticId::SemanticInvalidPrecisionMarker,
        ("SEM002", "name_not_type") => DiagnosticId::NameNotType,
        ("SEM002", "precision_marker_params") => DiagnosticId::PrecisionMarkerParams,
        ("SEM002", "precision_marker_shape") => DiagnosticId::SemanticPrecisionMarkerShape,
        ("SEM002", "qualified_type_middle_not_namespace") => {
            DiagnosticId::SemanticQualifiedTypeMiddleNotNamespace
        }
        ("SEM002", "qualified_type_not_exported") => DiagnosticId::SemanticQualifiedTypeNotExported,
        ("SEM002", "qualified_type_prefix_not_namespace") => {
            DiagnosticId::SemanticQualifiedTypePrefixNotNamespace
        }
        ("SEM002", WidthLowerIssue::REMOVED_DECIMAL_WIDTH) => {
            DiagnosticId::SemanticRemovedDecimalWidthD32
        }
        ("SEM002", "schema_unknown_type") => DiagnosticId::SchemaUnknownType,
        ("SEM002", "unknown_namespace") => DiagnosticId::SemanticUnknownNamespace,
        ("SEM002", "unknown_qualified_type") => DiagnosticId::UnknownQualifiedType,
        ("SEM002", "unknown_struct") => DiagnosticId::UnknownStruct,
        ("SEM002", "unknown_type") => DiagnosticId::UnknownType,
        ("SEM002", WidthLowerIssue::WIDTH_MARKER_PARAMS) => DiagnosticId::SemanticWidthMarkerParams,
        ("SEM004", "complex_field_missing") => DiagnosticId::ComplexFieldMissing,
        ("SEM004", "complex_field_unknown") => DiagnosticId::ComplexFieldUnknown,
        ("SEM004", "duplicate_variant_field") => DiagnosticId::DuplicateVariantField,
        ("SEM004", "instance_field_read_through_type") => {
            DiagnosticId::InstanceFieldReadThroughType
        }
        ("SEM004", "length_is_method") => DiagnosticId::LengthIsMethod,
        ("SEM004", "missing_required_struct_field") => DiagnosticId::MissingRequiredStructField,
        ("SEM004", "missing_variant_field_name") => DiagnosticId::MissingVariantFieldName,
        ("SEM004", "namespace_missing_export") => DiagnosticId::NamespaceMissingExport,
        ("SEM004", "optional_receiver_requires_chain") => {
            DiagnosticId::OptionalReceiverRequiresChain
        }
        ("SEM004", "ratio_field_missing") => DiagnosticId::RatioFieldMissing,
        ("SEM004", "static_field_read_through_instance") => {
            DiagnosticId::StaticFieldReadThroughInstance
        }
        ("SEM004", "struct_field_requires_value") => DiagnosticId::StructFieldRequiresValue,
        ("SEM004", "type_has_no_field") => DiagnosticId::TypeHasNoField,
        ("SEM004", "union_member_differs") => DiagnosticId::UnionMemberDiffers,
        ("SEM004", "union_member_not_common") => DiagnosticId::UnionMemberNotCommon,
        ("SEM004", "unknown_field") => DiagnosticId::UnknownField,
        ("SEM004", "unknown_method") => DiagnosticId::UnknownMethod,
        ("SEM004", "unknown_struct_field") => DiagnosticId::UnknownStructField,
        ("SEM004", "unknown_tuple_element_label") => DiagnosticId::SemanticUnknownTupleElementLabel,
        ("SEM004", "unknown_union_field") => DiagnosticId::UnknownUnionField,
        ("SEM004", "unknown_variant_field") => DiagnosticId::UnknownVariantField,
        ("SEM004", "width_constant_unknown") => DiagnosticId::WidthConstantUnknown,
        ("SEM005", "ad_route_duplicate") => DiagnosticId::AdRouteDuplicate,
        ("SEM005", "companion_name_collision") => DiagnosticId::CompanionNameCollision,
        ("SEM005", "conversio_registry_builtin_shadow") => {
            DiagnosticId::ConversionRegistryBuiltinShadow
        }
        ("SEM005", "conversio_registry_duplicate_pair") => {
            DiagnosticId::ConversionRegistryDuplicatePair
        }
        ("SEM005", "default_import_name_collision") => DiagnosticId::DefaultImportNameCollision,
        ("SEM005", "duplicate_commune_field") => DiagnosticId::DuplicateCommuneField,
        ("SEM005", "duplicate_definition") => DiagnosticId::DuplicateDefinition,
        ("SEM005", "inferred_import_name_collision") => DiagnosticId::InferredImportNameCollision,
        ("SEM005", "schema_duplicate_source") => DiagnosticId::SchemaDuplicateSource,
        ("SEM005", "schema_duplicate_visible") => DiagnosticId::SchemaDuplicateVisible,
        ("SEM005", "selective_import_duplicate_alias") => {
            DiagnosticId::SelectiveImportDuplicateAlias
        }
        ("SEM005", "union_variant_redeclares_shared_field") => {
            DiagnosticId::UnionVariantRedeclaresSharedField
        }
        ("SEM006", "import_absolute_path") => DiagnosticId::ImportAbsolutePath,
        ("SEM006", "import_bare_glyph") => DiagnosticId::ImportBareGlyph,
        ("SEM006", "import_interna_cross_package") => DiagnosticId::ImportInternalCrossPackage,
        ("SEM006", "import_module_private") => DiagnosticId::ImportModulePrivate,
        ("SEM006", "import_multiple_holes") => DiagnosticId::ImportMultipleHoles,
        ("SEM006", "import_parent_traversal") => DiagnosticId::ImportParentTraversal,
        ("SEM006", "import_positional_hole") => DiagnosticId::ImportPositionalHole,
        ("SEM006", "import_unknown_scheme") => DiagnosticId::ImportUnknownScheme,
        ("SEM006", "import_unknown_template") => DiagnosticId::ImportUnknownTemplate,
        ("SEM006", "kernel_glob_named_alias") => DiagnosticId::SemanticKernelGlobNamedAlias,
        ("SEM006", "kernel_glob_reexport") => DiagnosticId::KernelGlobReexport,
        ("SEM006", "kernel_invalid_path") => DiagnosticId::KernelInvalidPath,
        ("SEM006", "kernel_unknown_module") => DiagnosticId::SemanticKernelUnknownModule,
        ("SEM006", "selective_import_missing_member") => DiagnosticId::SelectiveImportMissingMember,
        ("SEM007", "constant_cycle") => DiagnosticId::ConstantCycle,
        ("SEM007", "type_alias_cycle") => DiagnosticId::TypeAliasCycle,
        ("SEM008", "annotation_extent_bare_value_name") => {
            DiagnosticId::AnnotationExtentBareValueName
        }
        ("SEM008", "array_destructuring_initializer") => {
            DiagnosticId::ArrayDestructuringInitializer
        }
        ("SEM008", "array_destructuring_not_expanded") => {
            DiagnosticId::ArrayDestructuringNotExpanded
        }
        ("SEM008", "ascii_format_hint_not_capacity") => {
            DiagnosticId::SemanticAsciiFormatHintNotCapacity
        }
        ("SEM008", "atomic_arity") => DiagnosticId::SemanticAtomicArity,
        ("SEM008", "atomic_compiler_owned_syntax") => DiagnosticId::AtomicCompilerOwnedSyntax,
        ("SEM008", "atomic_element") => DiagnosticId::SemanticAtomicElement,
        ("SEM008", "atomic_incomplete") => DiagnosticId::SemanticAtomicIncomplete,
        ("SEM008", "bounded_capacity_not_natural") => DiagnosticId::BoundedCapacityNotNatural,
        ("SEM008", "callable_posture_conflict") => DiagnosticId::CallablePostureConflict,
        ("SEM008", "capacity_hole_requires_size") => DiagnosticId::CapacityHoleRequiresSize,
        ("SEM008", WidthLowerIssue::CAPACITY_NEEDS_SIZE) => DiagnosticId::CapacityNeedsSize,
        ("SEM008", "comment_without_owner") => DiagnosticId::CommentWithoutOwner,
        ("SEM008", "complex_arity") => DiagnosticId::ComplexArity,
        ("SEM008", "complex_component_exponent_only_float") => {
            DiagnosticId::ComplexComponentExponentOnlyFloat
        }
        ("SEM008", "complex_component_not_binary_float") => {
            DiagnosticId::ComplexComponentNotBinaryFloat
        }
        ("SEM008", "complex_component_policy_float") => DiagnosticId::ComplexComponentPolicyFloat,
        ("SEM008", "complex_component_unsigned_float") => {
            DiagnosticId::ComplexComponentUnsignedFloat
        }
        ("SEM008", "constructor_affine_extent_unsupported") => {
            DiagnosticId::ConstructorAffineExtentUnsupported
        }
        ("SEM008", "constructor_extent_requires_term") => {
            DiagnosticId::ConstructorExtentRequiresTerm
        }
        ("SEM008", "constructor_register_extent_requires_literal") => {
            DiagnosticId::ConstructorRegisterExtentRequiresLiteral
        }
        ("SEM008", "constructor_requires_extent_type") => {
            DiagnosticId::ConstructorRequiresExtentType
        }
        ("SEM008", "conversio_both_ends_foreign") => DiagnosticId::ConversionBothEndsForeign,
        ("SEM008", "conversio_generic_row") => DiagnosticId::ConversionGenericRow,
        ("SEM008", "conversio_impure_body") => DiagnosticId::ConversionImpureBody,
        ("SEM008", "conversio_self_pair") => DiagnosticId::ConversionSelfPair,
        ("SEM008", "conversio_signature") => DiagnosticId::ConversionSignature,
        ("SEM008", "copia_arity") => DiagnosticId::CopiaArity,
        ("SEM008", "cursor_arity") => DiagnosticId::CursorArity,
        ("SEM008", "discerne_casu_pattern_required") => DiagnosticId::MatchCasePatternRequired,
        ("SEM008", "discerne_pattern_count") => DiagnosticId::MatchPatternCount,
        ("SEM008", "discerne_subject_required") => DiagnosticId::MatchSubjectRequired,
        ("SEM008", "ego_outside_method") => DiagnosticId::SelfOutsideMethod,
        ("SEM008", "elige_case_value_shape") => DiagnosticId::SwitchCaseValueShape,
        ("SEM008", "empty_intersection_type") => DiagnosticId::EmptyIntersectionType,
        ("SEM008", "empty_path_pattern") => DiagnosticId::EmptyPathPattern,
        ("SEM008", "empty_qualified_type_path") => DiagnosticId::EmptyQualifiedTypePath,
        ("SEM008", "empty_union_type") => DiagnosticId::EmptyUnionType,
        ("SEM008", "ex_destructuring_not_expanded") => DiagnosticId::OwnDestructuringNotExpanded,
        ("SEM008", "fac_machina_nested") => DiagnosticId::DoDeviceNested,
        ("SEM008", "figura_arithmetic_invalid") => DiagnosticId::ShapeArithmeticInvalid,
        ("SEM008", "figura_not_index_param") => DiagnosticId::SemanticShapeNotIndexParam,
        ("SEM008", "figura_type_param_in_index") => DiagnosticId::ShapeTypeParamInIndex,
        ("SEM008", "figura_unknown_index") => DiagnosticId::SemanticShapeUnknownIndex008,
        ("SEM008", "filum_group_lowering_pending") => DiagnosticId::LaneGroupLoweringPending,
        ("SEM008", "filum_group_reduction_mode") => DiagnosticId::LaneGroupReductionMode,
        ("SEM008", "forma_builtin_missing") => DiagnosticId::ShapeBuiltinMissing,
        ("SEM008", "forma_literal_lowering_path") => DiagnosticId::ShapeLiteralLoweringPath,
        ("SEM008", "forma_literal_pattern") => DiagnosticId::ShapeLiteralPattern,
        ("SEM008", "forma_params_field_missing") => DiagnosticId::ShapeParamsFieldMissing,
        ("SEM008", "forma_template_field_missing") => DiagnosticId::ShapeTemplateFieldMissing,
        ("SEM008", "generic_argument_arity_mismatch") => DiagnosticId::GenericArgumentArityMismatch,
        ("SEM008", "generic_argument_kind_mismatch") => DiagnosticId::GenericArgumentKindMismatch,
        ("SEM008", "generic_call_size_shape_unsupported") => {
            DiagnosticId::GenericCallSizeShapeUnsupported
        }
        ("SEM008", "generic_policy_argument_in_type_position") => {
            DiagnosticId::GenericPolicyArgumentInTypePosition
        }
        ("SEM008", "generic_size_argument_in_type_position") => {
            DiagnosticId::GenericSizeArgumentInTypePosition
        }
        ("SEM008", "generic_type_argument_in_size_position") => {
            DiagnosticId::GenericTypeArgumentInSizePosition
        }
        ("SEM008", "implet_bound_on_type_declaration") => {
            DiagnosticId::ImplementsBoundOnTypeDeclaration
        }
        ("SEM008", "instans_precision_params") => DiagnosticId::InstansPrecisionParams,
        ("SEM008", "intersection_primitive_operand") => DiagnosticId::IntersectionPrimitiveOperand,
        ("SEM008", "intervallum_arity") => DiagnosticId::IntervalArity,
        ("SEM008", "intervallum_bound") => DiagnosticId::IntervalBound,
        ("SEM008", "intervallum_step_bound_not_integer") => {
            DiagnosticId::IntervalStepBoundNotInteger
        }
        ("SEM008", "intervallum_step_must_be_constant") => DiagnosticId::IntervalStepMustBeConstant,
        ("SEM008", "invalid_lowered_expression") => DiagnosticId::InvalidLoweredExpression,
        ("SEM008", "invalid_precision_marker") => DiagnosticId::SemanticInvalidPrecisionMarker008,
        ("SEM008", "itera_apud_requires_ex") => DiagnosticId::ForLoopCoordRequiresSource,
        ("SEM008", "itera_binder_clause_shape_mismatch") => {
            DiagnosticId::ForLoopBinderClauseShapeMismatch
        }
        ("SEM008", "itera_binder_pattern_unsupported") => {
            DiagnosticId::ForLoopBinderPatternUnsupported
        }
        ("SEM008", "itera_filum_range_requires_zero_origin") => {
            DiagnosticId::ForLoopLaneRangeRequiresZeroOrigin
        }
        ("SEM008", "itera_filum_requires_single_source") => {
            DiagnosticId::ForLoopLaneRequiresSingleSource
        }
        ("SEM008", "itera_lockstep_binder_pattern_unsupported") => {
            DiagnosticId::ForLoopLockstepBinderPatternUnsupported
        }
        ("SEM008", "itera_lockstep_mixed_source_modes") => {
            DiagnosticId::ForLoopLockstepMixedSourceModes
        }
        ("SEM008", "iuncta_type_arg_shape") => DiagnosticId::TupleTypeArgShape,
        ("SEM008", "iuncta_union_type_arg_unsupported") => {
            DiagnosticId::TupleUnionTypeArgUnsupported
        }
        ("SEM008", "json_valor_pattern") => DiagnosticId::JsonValorPattern,
        ("SEM008", "kernel_glob_call_shape") => DiagnosticId::KernelGlobCallShape,
        ("SEM008", "kernel_glob_named_alias") => DiagnosticId::SemanticKernelGlobNamedAlias008,
        ("SEM008", "kernel_unknown_module") => DiagnosticId::SemanticKernelUnknownModule008,
        ("SEM008", "labeled_actual_non_template_call") => {
            DiagnosticId::SemanticLabeledActualNotTemplateCall
        }
        ("SEM008", WidthLowerIssue::LIST_COUNT_NEEDS_SIZE) => DiagnosticId::ListCountNeedsSize,
        ("SEM008", "lista_arity") => DiagnosticId::ListArity,
        ("SEM008", "matrix_incomplete") => DiagnosticId::SemanticMatrixIncomplete,
        ("SEM008", "matrix_missing_figura") => DiagnosticId::SemanticMatrixMissingShape,
        ("SEM008", "matrix_shape_two_dim") => DiagnosticId::SemanticMatrixShapeTwoDim,
        ("SEM008", "missing_resolved_type_alias") => DiagnosticId::MissingResolvedTypeAlias,
        ("SEM008", "missing_type_alias_symbol") => DiagnosticId::MissingTypeAliasSymbol,
        ("SEM008", "missing_type_symbol_info") => DiagnosticId::MissingTypeSymbolInfo,
        ("SEM008", "mixed_template_actuals_unsupported") => {
            DiagnosticId::MixedTemplateActualsUnsupported
        }
        ("SEM008", WidthLowerIssue::MODULAR_WORD_UNSIGNED_WIDTH_REQUIRED) => {
            DiagnosticId::ModularWordUnsignedWidthRequired
        }
        ("SEM008", WidthLowerIssue::MODULAR_WORD_WIDTH_REQUIRED) => {
            DiagnosticId::ModularWordWidthRequired
        }
        ("SEM008", WidthLowerIssue::MODULAR_WORD_WIDTH_SHAPE) => {
            DiagnosticId::ModularWordWidthShape
        }
        ("SEM008", "mutable_pattern_binding") => DiagnosticId::MutablePatternBinding,
        ("SEM008", "nan_pattern") => DiagnosticId::NanPattern,
        ("SEM008", "nested_access_marker") => DiagnosticId::NestedAccessMarker,
        ("SEM008", "nested_array_destructuring") => DiagnosticId::NestedArrayDestructuring,
        ("SEM008", "nested_object_destructuring") => DiagnosticId::NestedObjectDestructuring,
        ("SEM008", "nucleum_async") => DiagnosticId::KernelAsync,
        ("SEM008", "nucleum_block_exit_crosses_boundary") => {
            DiagnosticId::KernelBlockExitCrossesBoundary
        }
        ("SEM008", "nucleum_extent_unproven") => DiagnosticId::KernelExtentUnproven,
        ("SEM008", "nucleum_f64") => DiagnosticId::KernelF64,
        ("SEM008", "nucleum_host_call") => DiagnosticId::KernelHostCall,
        ("SEM008", "nucleum_host_effect") => DiagnosticId::KernelHostEffect,
        ("SEM008", "nucleum_host_type") => DiagnosticId::KernelHostType,
        ("SEM008", "nucleum_int_not_allowed") => DiagnosticId::KernelIntNotAllowed,
        ("SEM008", "nucleum_loop_control_not_built") => DiagnosticId::KernelLoopControlNotBuilt,
        ("SEM008", "nucleum_packed_tensor_write_unsupported") => {
            DiagnosticId::KernelPackedTensorWriteUnsupported
        }
        ("SEM008", "nucleum_policy_callback_missing") => DiagnosticId::KernelPolicyCallbackMissing,
        ("SEM008", "nucleum_private_host_call") => DiagnosticId::KernelPrivateHostCall,
        ("SEM008", "nucleum_ranged_policy_not_built") => DiagnosticId::KernelRangedPolicyNotBuilt,
        ("SEM008", "nucleum_raw_lane_id") => DiagnosticId::KernelRawLaneId,
        ("SEM008", "nucleum_raw_lane_id_param") => DiagnosticId::KernelRawLaneIdParam,
        ("SEM008", "nucleum_recovery") => DiagnosticId::KernelRecovery,
        ("SEM008", "nucleum_region_alloc_not_built") => DiagnosticId::KernelRegionAllocNotBuilt,
        ("SEM008", "nucleum_region_device_read_not_built") => {
            DiagnosticId::KernelRegionDeviceReadNotBuilt
        }
        ("SEM008", "nucleum_region_lane_loop_not_built") => {
            DiagnosticId::KernelRegionLaneLoopNotBuilt
        }
        ("SEM008", "nucleum_saturating_float_not_built") => {
            DiagnosticId::KernelSaturatingFloatNotBuilt
        }
        ("SEM008", "nucleum_trapping_store") => DiagnosticId::KernelTrappingStore,
        ("SEM008", "nucleum_typed_error_channel") => DiagnosticId::KernelTypedErrorChannel,
        ("SEM008", "nucleum_unbounded_list_size") => DiagnosticId::KernelUnboundedListSize,
        ("SEM008", "nucleum_unbounded_loop") => DiagnosticId::KernelUnboundedLoop,
        ("SEM008", "nucleum_wide_intermediate") => DiagnosticId::KernelWideIntermediate,
        ("SEM008", "nucleum_workgroup") => DiagnosticId::KernelWorkgroup,
        ("SEM008", "object_destructuring_initializer") => {
            DiagnosticId::ObjectDestructuringInitializer
        }
        ("SEM008", "object_destructuring_not_expanded") => {
            DiagnosticId::ObjectDestructuringNotExpanded
        }
        ("SEM008", WidthLowerIssue::PARAM_FLOAT_EXTENT_NOT_STATIC) => {
            DiagnosticId::ParamFloatExtentNotStatic
        }
        ("SEM008", WidthLowerIssue::PARAM_FLOAT_INVALID_FORMAT) => {
            DiagnosticId::ParamFloatInvalidFormat
        }
        ("SEM008", WidthLowerIssue::PARAM_INT_EXTENT_NOT_STATIC) => {
            DiagnosticId::ParamIntExtentNotStatic
        }
        ("SEM008", WidthLowerIssue::PARAM_INT_INVALID_WIDTH) => DiagnosticId::ParamIntInvalidWidth,
        ("SEM008", "policy_hole_conflict") => DiagnosticId::PolicyHoleConflict,
        ("SEM008", "policy_hole_in_signature") => DiagnosticId::PolicyHoleInSignature,
        ("SEM008", "policy_hole_requires_via") => DiagnosticId::PolicyHoleRequiresVia,
        ("SEM008", "policy_hole_unsolved") => DiagnosticId::PolicyHoleUnsolved,
        ("SEM008", "precision_marker_shape") => DiagnosticId::SemanticPrecisionMarkerShape008,
        ("SEM008", "primitive_params") => DiagnosticId::PrimitiveParams,
        ("SEM008", "promissum_arity") => DiagnosticId::PromiseArity,
        ("SEM008", "qualified_type_middle_not_namespace") => {
            DiagnosticId::SemanticQualifiedTypeMiddleNotNamespace008
        }
        ("SEM008", "qualified_type_not_exported") => {
            DiagnosticId::SemanticQualifiedTypeNotExported008
        }
        ("SEM008", "qualified_type_prefix_not_namespace") => {
            DiagnosticId::SemanticQualifiedTypePrefixNotNamespace008
        }
        ("SEM008", "queue_arity") => DiagnosticId::QueueArity,
        ("SEM008", "radix_typus_allowed_type_not_concrete") => {
            DiagnosticId::RadixTypeAllowedTypeNotConcrete
        }
        ("SEM008", "radix_typus_bounded_param") => DiagnosticId::RadixTypeBoundedParam,
        ("SEM008", "radix_typus_non_type_param") => DiagnosticId::RadixTypeNotTypeParam,
        ("SEM008", "radix_typus_unknown_generic") => DiagnosticId::RadixTypeUnknownGeneric,
        ("SEM008", WidthLowerIssue::RANGED_LIST_BOUND_NEGATIVE) => {
            DiagnosticId::RangedListBoundNegative
        }
        ("SEM008", WidthLowerIssue::RANGED_LIST_BOUND_NOT_CONSTANT) => {
            DiagnosticId::RangedListBoundNotConstant
        }
        ("SEM008", WidthLowerIssue::RANGED_LIST_POLICY_WORD) => DiagnosticId::RangedListPolicyWord,
        ("SEM008", WidthLowerIssue::RANGED_LIST_EMPTY) => DiagnosticId::RangedListRangeEmpty,
        ("SEM008", WidthLowerIssue::RANGED_ARITY) => DiagnosticId::RangedPolicyArity,
        ("SEM008", WidthLowerIssue::RANGED_BOUND_NOT_CONSTANT) => {
            DiagnosticId::RangedPolicyBoundNotConstant
        }
        ("SEM008", WidthLowerIssue::RANGED_BOUND_VALUE_NAME) => {
            DiagnosticId::RangedPolicyBoundValueName
        }
        ("SEM008", WidthLowerIssue::RANGED_FLOAT_BOUND_ON_INTEGER) => {
            DiagnosticId::RangedPolicyFloatBoundIntegerWidth
        }
        ("SEM008", WidthLowerIssue::RANGED_EMPTY) => DiagnosticId::RangedPolicyRangeEmpty,
        ("SEM008", WidthLowerIssue::RANGED_OUTSIDE_WIDTH) => {
            DiagnosticId::RangedPolicyRangeOutsideWidth
        }
        ("SEM008", WidthLowerIssue::RANGED_UNSIGNED_NEGATIVE) => {
            DiagnosticId::RangedPolicyUnsignedNegativeBound
        }
        ("SEM008", WidthLowerIssue::RANGED_WIDTH_UNSUPPORTED) => {
            DiagnosticId::RangedPolicyWidthUnsupported
        }
        ("SEM008", WidthLowerIssue::RANGED_POLICY_WORD_REQUIRED) => {
            DiagnosticId::RangedPolicyWordRequired
        }
        ("SEM008", "ranged_witness_store_not_built") => DiagnosticId::RangedWitnessStoreNotBuilt,
        ("SEM008", "ratio_type_arg_shape") => DiagnosticId::RatioTypeArgShape,
        ("SEM008", "ratio_union_type_arg_unsupported") => {
            DiagnosticId::RatioUnionTypeArgUnsupported
        }
        ("SEM008", "reducta_carry_not_lowered") => DiagnosticId::ReductionCarryNotLowered,
        ("SEM008", "reducta_lockstep_unsupported") => DiagnosticId::ReductionLockstepUnsupported,
        ("SEM008", "regex_literal_pattern") => DiagnosticId::RegexLiteralPattern,
        ("SEM008", "region_facts_not_built") => DiagnosticId::RegionFactsNotBuilt,
        ("SEM008", WidthLowerIssue::REMOVED_DECIMAL_WIDTH) => {
            DiagnosticId::SemanticRemovedDecimalWidthD32008
        }
        ("SEM008", WidthLowerIssue::SATURATING_WORD_WIDTH_REQUIRED) => {
            DiagnosticId::SaturatingWordWidthRequired
        }
        ("SEM008", WidthLowerIssue::SATURATING_WORD_WIDTH_SHAPE) => {
            DiagnosticId::SaturatingWordWidthShape
        }
        ("SEM008", "scalar_access_marker") => DiagnosticId::ScalarAccessMarker,
        ("SEM008", "schema_nested_column") => DiagnosticId::SchemaNestedColumn,
        ("SEM008", "scrinium_arity") => DiagnosticId::ScriniumArity,
        ("SEM008", "scrinium_missing_builtin") => DiagnosticId::ScriniumMissingBuiltin,
        ("SEM008", "selective_import_kernel_glob_unsupported") => {
            DiagnosticId::SelectiveImportKernelGlobUnsupported
        }
        ("SEM008", "series_params") => DiagnosticId::SeriesParams,
        ("SEM008", "sermo_arity") => DiagnosticId::StreamArity,
        ("SEM008", "sermo_missing_builtin") => DiagnosticId::StreamMissingBuiltin,
        ("SEM008", "signature_position_hole") => DiagnosticId::SignaturePositionHole,
        ("SEM008", "size_lift_negative") => DiagnosticId::LowerSizeLiftNegative,
        ("SEM008", "size_shape_dimension_unsupported") => {
            DiagnosticId::SizeShapeDimensionUnsupported
        }
        ("SEM008", "size_shape_outside_call_args") => DiagnosticId::SizeShapeOutsideCallArgs,
        ("SEM008", "size_slot_bare_value_name") => DiagnosticId::SizeSlotBareValueName,
        ("SEM008", "sparsa_element_non_numeric") => DiagnosticId::SparsaElementNotNumeric,
        ("SEM008", "sparsa_incomplete") => DiagnosticId::SemanticSparsaIncomplete,
        ("SEM008", "sparsa_missing_figura") => DiagnosticId::SemanticSparsaMissingShape,
        ("SEM008", "stack_arity") => DiagnosticId::StackArity,
        ("SEM008", "standalone_width_internal") => DiagnosticId::StandaloneWidthInternal,
        ("SEM008", "tabula_arity") => DiagnosticId::MapArity,
        ("SEM008", "tabulae_arity") => DiagnosticId::TabulaeArity,
        ("SEM008", "template_application_arity_mismatch") => {
            DiagnosticId::TemplateApplicationArityMismatch
        }
        ("SEM008", "template_hole_index_gap") => DiagnosticId::TemplateHoleIndexGap,
        ("SEM008", "template_type_args") => DiagnosticId::TemplateTypeArgs,
        ("SEM008", crate::numeric_width::TENSOR_ELEMENT_UNBOUNDED_ISSUE) => {
            DiagnosticId::TensorElementUnbounded
        }
        ("SEM008", "tensor_incomplete") => DiagnosticId::SemanticTensorIncomplete,
        ("SEM008", "tensor_missing_figura") => DiagnosticId::SemanticTensorMissingShape,
        ("SEM008", "top_level_identifier_binding") => DiagnosticId::TopLevelIdentifierBinding,
        ("SEM008", "top_level_initializer") => DiagnosticId::TopLevelInitializer,
        ("SEM008", "top_level_statement_beside_entry") => {
            DiagnosticId::TopLevelStatementBesideEntry
        }
        ("SEM008", WidthLowerIssue::TRAPPING_WORD_WIDTH_REQUIRED) => {
            DiagnosticId::TrappingWordWidthRequired
        }
        ("SEM008", WidthLowerIssue::TRAPPING_WORD_WIDTH_SHAPE) => {
            DiagnosticId::TrappingWordWidthShape
        }
        ("SEM008", "type_alias_cycle") => DiagnosticId::LowerTypeAliasCycle,
        ("SEM008", "type_name_not_type") => DiagnosticId::TypeNameNotType,
        ("SEM008", "type_pattern_binding_arity") => DiagnosticId::TypePatternBindingArity,
        ("SEM008", "type_pattern_binding_required") => DiagnosticId::TypePatternBindingRequired,
        ("SEM008", "undefined_name") => DiagnosticId::UndefinedName,
        ("SEM008", "unfillable_template_hole") => DiagnosticId::UnfillableTemplateHole,
        ("SEM008", "unhandled_statement_kind") => DiagnosticId::UnhandledStatementKind,
        ("SEM008", "union_only_nihil") => DiagnosticId::UnionOnlyNone,
        ("SEM008", "unknown_finge_variant") => DiagnosticId::UnknownVariantVariant,
        ("SEM008", "unknown_interface") => DiagnosticId::UnknownInterface,
        ("SEM008", "unknown_lowering_error") => DiagnosticId::UnknownLoweringError,
        ("SEM008", "unknown_namespace") => DiagnosticId::SemanticUnknownNamespace008,
        ("SEM008", "unknown_template_hole_label") => DiagnosticId::UnknownTemplateHoleLabel,
        ("SEM008", "unknown_tuple_element_label") => {
            DiagnosticId::SemanticUnknownTupleElementLabel008
        }
        ("SEM008", "unknown_type_lowering_error") => DiagnosticId::UnknownTypeLoweringError,
        ("SEM008", "unknown_type_name") => DiagnosticId::UnknownTypeName,
        ("SEM008", "unknown_variant") => DiagnosticId::LowerUnknownVariant,
        ("SEM008", WidthLowerIssue::UNSUPPORTED_MODULAR_WORD_WIDTH) => {
            DiagnosticId::UnsupportedModularWordWidth
        }
        ("SEM008", WidthLowerIssue::UNSUPPORTED_SATURATING_WORD_WIDTH) => {
            DiagnosticId::UnsupportedSaturatingWordWidth
        }
        ("SEM008", WidthLowerIssue::UNSUPPORTED_TRAPPING_WORD_WIDTH) => {
            DiagnosticId::UnsupportedTrappingWordWidth
        }
        ("SEM008", WidthLowerIssue::VECTOR_WIDTH_NEEDS_SIZE) => DiagnosticId::VectorWidthNeedsSize,
        ("SEM008", "vector_width_single_dim") => DiagnosticId::VectorWidthSingleDim,
        ("SEM008", WidthLowerIssue::WIDTH_MARKER_PARAMS) => {
            DiagnosticId::SemanticWidthMarkerParams008
        }
        ("SEM009", "alias_collides_with_path") => DiagnosticId::AliasCollidesWithPath,
        ("SEM009", "cli_on_non_incipit") => DiagnosticId::CliOnNotMain,
        ("SEM009", "command_global_surface") => DiagnosticId::CommandGlobalSurface,
        ("SEM009", "command_params_unsupported") => DiagnosticId::CommandParamsUnsupported,
        ("SEM009", "duplicate_binding") => DiagnosticId::DuplicateBinding,
        ("SEM009", "duplicate_cli_entry") => DiagnosticId::DuplicateCliEntry,
        ("SEM009", "duplicate_command_alias") => DiagnosticId::DuplicateCommandAlias,
        ("SEM009", "duplicate_command_path") => DiagnosticId::DuplicateCommandPath,
        ("SEM009", "duplicate_long_flag") => DiagnosticId::DuplicateLongFlag,
        ("SEM009", "duplicate_rest_operand") => DiagnosticId::DuplicateRestOperand,
        ("SEM009", "duplicate_short_flag") => DiagnosticId::DuplicateShortFlag,
        ("SEM009", "global_operand_placement") => DiagnosticId::GlobalOperandPlacement,
        ("SEM009", "global_option_placement") => DiagnosticId::GlobalOptionPlacement,
        ("SEM009", "imperium_on_non_func") => DiagnosticId::ImperiumOnNotFunc,
        ("SEM009", "invalid_command_alias") => DiagnosticId::InvalidCommandAlias,
        ("SEM009", "invalid_command_path") => DiagnosticId::InvalidCommandPath,
        ("SEM009", "invalid_long_flag") => DiagnosticId::InvalidLongFlag,
        ("SEM009", "invalid_short_flag") => DiagnosticId::InvalidShortFlag,
        ("SEM009", "list_element_not_named") => DiagnosticId::ListElementNotNamed,
        ("SEM009", "local_operand_global_collision") => DiagnosticId::LocalOperandGlobalCollision,
        ("SEM009", "local_option_global_collision") => DiagnosticId::LocalOptionGlobalCollision,
        ("SEM009", "malformed_annotation") => DiagnosticId::MalformedAnnotation,
        ("SEM009", "missing_entry_argument") => DiagnosticId::MissingEntryArgument,
        ("SEM009", "missing_option_flag") => DiagnosticId::MissingOptionFlag,
        ("SEM009", "mounted_module_root_cli") => DiagnosticId::MountedModuleRootCli,
        ("SEM009", "nested_module_mount") => DiagnosticId::NestedModuleMount,
        ("SEM009", "operand_after_rest") => DiagnosticId::OperandAfterRest,
        ("SEM009", "orphan_cli_surface") => DiagnosticId::OrphanCliSurface,
        ("SEM009", "rest_not_final") => DiagnosticId::RestNotFinal,
        ("SEM009", "subcommand_local_surface") => DiagnosticId::SubcommandLocalSurface,
        ("SEM009", "subcommand_root_body") => DiagnosticId::SubcommandRootBody,
        ("SEM009", "unsupported_list_element_type") => DiagnosticId::UnsupportedListElementType,
        ("SEM009", "unsupported_type") => DiagnosticId::UnsupportedType,
        ("SEM009", "unsupported_type_shape") => DiagnosticId::UnsupportedTypeShape,
        ("SEM010", "ad_route_opener_missing") => DiagnosticId::AdRouteOpenerMissing,
        ("SEM010", "ad_route_opener_type_mismatch") => DiagnosticId::AdRouteOpenerTypeMismatch,
        ("SEM010", "ad_route_opener_unexpected") => DiagnosticId::AdRouteOpenerUnexpected,
        ("SEM010", "answer_handler_send_closed") => DiagnosticId::AnswerHandlerSendClosed,
        ("SEM010", "argument_type_mismatch") => DiagnosticId::SemanticArgumentTypeMismatch,
        ("SEM010", "array_element_type_mismatch") => DiagnosticId::ArrayElementTypeMismatch,
        ("SEM010", "array_spread_element_type_mismatch") => {
            DiagnosticId::ArraySpreadElementTypeMismatch
        }
        ("SEM010", "assert_condition_type_mismatch") => DiagnosticId::AssertConditionTypeMismatch,
        ("SEM010", "assignment_type_mismatch") => DiagnosticId::AssignmentTypeMismatch,
        ("SEM010", "atomic_arity") => DiagnosticId::SemanticAtomicArity010,
        ("SEM010", "atomic_element") => DiagnosticId::SemanticAtomicElement010,
        ("SEM010", "atomic_incomplete") => DiagnosticId::SemanticAtomicIncomplete010,
        ("SEM010", "await_bind_requires_async_context") => {
            DiagnosticId::AwaitBindRequiresAsyncContext
        }
        ("SEM010", "await_bind_requires_promissum") => DiagnosticId::AwaitBindRequiresPromise,
        ("SEM010", "await_failable_alternate_type_mismatch") => {
            DiagnosticId::AwaitFailableAlternateTypeMismatch
        }
        ("SEM010", "await_failable_requires_alternate_exit") => {
            DiagnosticId::AwaitFailableRequiresAlternateExit
        }
        ("SEM010", "axis_reduction_extent_unknown") => DiagnosticId::AxisReductionExtentUnknown,
        ("SEM010", "axis_reduction_mean_requires_float") => {
            DiagnosticId::AxisReductionMeanRequiresFloat
        }
        ("SEM010", "axis_reduction_not_constant") => DiagnosticId::AxisReductionNotConstant,
        ("SEM010", "axis_reduction_out_of_range") => DiagnosticId::AxisReductionOutOfRange,
        ("SEM010", "axis_reduction_rank_unsupported") => DiagnosticId::AxisReductionRankUnsupported,
        ("SEM010", "axis_reduction_repeated") => DiagnosticId::AxisReductionRepeated,
        ("SEM010", "bits_literal_out_of_range") => DiagnosticId::BitsLiteralOutOfRange,
        ("SEM010", "boolean_operand_required") => DiagnosticId::SemanticBooleanOperandRequired,
        ("SEM010", "boolean_operands_required") => DiagnosticId::SemanticBooleanOperandsRequired,
        ("SEM010", "bounded_ascii_requires_explicit_text_conversion") => {
            DiagnosticId::BoundedAsciiRequiresExplicitTextConversion
        }
        ("SEM010", "break_in_thread_body") => DiagnosticId::BreakInThreadBody,
        ("SEM010", "call_default_type_mismatch") => DiagnosticId::CallDefaultTypeMismatch,
        ("SEM010", "callee_not_callable") => DiagnosticId::SemanticCalleeNotCallable,
        ("SEM010", "cede_requires_generator") => DiagnosticId::YieldRequiresGenerator,
        ("SEM010", "cede_requires_promissum") => DiagnosticId::YieldRequiresPromise,
        ("SEM010", "closure_parameter_type_mismatch") => DiagnosticId::ClosureParameterTypeMismatch,
        ("SEM010", "closure_return_type_mismatch") => DiagnosticId::ClosureReturnTypeMismatch,
        ("SEM010", "coalesce_each_requires_tensor") => DiagnosticId::CoalesceEachRequiresTensor,
        ("SEM010", "coalesce_fallback_type_mismatch") => DiagnosticId::CoalesceFallbackTypeMismatch,
        ("SEM010", "common_type_mismatch") => DiagnosticId::CommonTypeMismatch,
        ("SEM010", "constant_annotation_mismatch") => DiagnosticId::ConstantAnnotationMismatch,
        ("SEM010", "construction_source_type_mismatch") => {
            DiagnosticId::ConstructionSourceTypeMismatch
        }
        ("SEM010", "conversio_assign_inference_hole_destination") => {
            DiagnosticId::ConversionAssignInferenceHoleDestination
        }
        ("SEM010", "conversio_failure_channel_type_mismatch") => {
            DiagnosticId::ConversionFailureChannelTypeMismatch
        }
        ("SEM010", "conversio_recovery_type_mismatch") => {
            DiagnosticId::ConversionRecoveryTypeMismatch
        }
        ("SEM010", "copia_element_not_hashable") => DiagnosticId::CopiaElementNotHashable,
        ("SEM010", "copy_into_type_mismatch") => DiagnosticId::CopyIntoTypeMismatch,
        ("SEM010", "copy_into_value_used") => DiagnosticId::CopyIntoValueUsed,
        ("SEM010", "cursor_iteration_requires_ex") => DiagnosticId::CursorIterationRequiresOwn,
        ("SEM010", "decimal_literal_out_of_range") => DiagnosticId::DecimalLiteralOutOfRange,
        ("SEM010", "discerne_arm_not_member") => DiagnosticId::MatchArmNotMember,
        ("SEM010", "discerne_family_pattern_ambiguous") => {
            DiagnosticId::MatchFamilyPatternAmbiguous
        }
        ("SEM010", "discerne_literal_arm_not_in_closed_set") => {
            DiagnosticId::MatchLiteralArmNotInClosedSet
        }
        ("SEM010", "discerne_pattern_not_in_closed_set") => {
            DiagnosticId::MatchPatternNotInClosedSet
        }
        ("SEM010", "discerne_subject_not_in_closed_set") => {
            DiagnosticId::MatchSubjectNotInClosedSet
        }
        ("SEM010", "equality_exact_types_required") => DiagnosticId::EqualityExactTypesRequired,
        ("SEM010", "equality_field_not_comparable") => DiagnosticId::EqualityFieldNotComparable,
        ("SEM010", "expanded_axis_not_constant") => DiagnosticId::ExpandedAxisNotConstant,
        ("SEM010", "expanded_axis_out_of_range") => DiagnosticId::ExpandedAxisOutOfRange,
        ("SEM010", "expanded_axis_rank_mismatch") => DiagnosticId::ExpandedAxisRankMismatch,
        ("SEM010", "expression_type_mismatch") => DiagnosticId::ExpressionTypeMismatch,
        ("SEM010", "failable_call_enclosing_error_type_mismatch") => {
            DiagnosticId::FailableCallEnclosingErrorTypeMismatch
        }
        ("SEM010", "failable_call_handler_error_type_mismatch") => {
            DiagnosticId::FailableCallHandlerErrorTypeMismatch
        }
        ("SEM010", "field_default_type_mismatch") => DiagnosticId::FieldDefaultTypeMismatch,
        ("SEM010", "field_initializer_type_mismatch") => DiagnosticId::FieldInitializerTypeMismatch,
        ("SEM010", "figura_not_index_param") => DiagnosticId::SemanticShapeNotIndexParam010,
        ("SEM010", "filum_group_nested") => DiagnosticId::LaneGroupNested,
        ("SEM010", "filum_independence_unproven") => DiagnosticId::LaneIndependenceUnproven,
        ("SEM010", "float_constant_inexact") => DiagnosticId::FloatConstantInexact,
        ("SEM010", "float_constant_out_of_range") => DiagnosticId::FloatConstantOutOfRange,
        ("SEM010", "free_closure_capture_forbidden") => DiagnosticId::FreeClosureCaptureForbidden,
        ("SEM010", "gradient_expression_unsupported") => {
            DiagnosticId::SemanticGradientExpressionUnsupported
        }
        ("SEM010", "iace_requires_alternate_exit") => DiagnosticId::ThrowRequiresAlternateExit,
        ("SEM010", "iace_value_type_mismatch") => DiagnosticId::ThrowValueTypeMismatch,
        ("SEM010", "ignored_expression_result_must_resolve") => {
            DiagnosticId::IgnoredExpressionResultMustResolve
        }
        ("SEM010", "implet_contract_arity") => DiagnosticId::ImplementsContractArity,
        ("SEM010", "implet_method_signature_mismatch") => {
            DiagnosticId::ImplementsMethodSignatureMismatch
        }
        ("SEM010", "implet_missing_assoc_size") => DiagnosticId::ImplementsMissingAssocSize,
        ("SEM010", "implet_missing_method") => DiagnosticId::ImplementsMissingMethod,
        ("SEM010", "implet_requires_implendum") => DiagnosticId::ImplementsRequiresInterface,
        ("SEM010", "import_conversion_required") => DiagnosticId::ImportConversionRequired,
        ("SEM010", "incompatible_return_types") => DiagnosticId::IncompatibleReturnTypes,
        ("SEM010", "incompatible_tensor_index") => DiagnosticId::IncompatibleTensorIndex,
        ("SEM010", "initializer_annotation_mismatch") => {
            DiagnosticId::InitializerAnnotationMismatch
        }
        ("SEM010", "instans_ordering_operands_required") => {
            DiagnosticId::SemanticInstansOrderingOperandsRequired
        }
        ("SEM010", "integer_operand_required") => DiagnosticId::SemanticIntegerOperandRequired,
        ("SEM010", "integer_operands_required") => DiagnosticId::SemanticIntegerOperandsRequired,
        ("SEM010", "integer_quotient_to_float_requires_true_division") => {
            DiagnosticId::IntegerQuotientToFloatRequiresTrueDivision
        }
        ("SEM010", "integer_to_float_requires_conversio") => {
            DiagnosticId::IntegerToFloatRequiresConversion
        }
        ("SEM010", "interface_assoc_size_unsupported_not_yet") => {
            DiagnosticId::InterfaceAssocSizeUnsupportedNotYet
        }
        ("SEM010", "intervallum_bound_required") => DiagnosticId::SemanticIntervalBoundRequired,
        ("SEM010", "intervallum_value_step_unsupported") => {
            DiagnosticId::IntervalValueStepUnsupported
        }
        ("SEM010", "invalid_cast") => DiagnosticId::InvalidCast,
        ("SEM010", "itera_ab_source_requires_range") => DiagnosticId::ForLoopAbSourceRequiresRange,
        ("SEM010", "itera_apud_arity_mismatch") => DiagnosticId::ForLoopApudArityMismatch,
        ("SEM010", "itera_apud_head_arity_mismatch") => DiagnosticId::ForLoopApudHeadArityMismatch,
        ("SEM010", "itera_apud_range_requires_zero_origin") => {
            DiagnosticId::ForLoopApudRangeRequiresZeroOrigin
        }
        ("SEM010", "itera_apud_requires_ex") => DiagnosticId::ForLoopApudRequiresOwn,
        ("SEM010", "itera_apud_requires_indexed_iterable") => {
            DiagnosticId::ForLoopApudRequiresIndexedIterable
        }
        ("SEM010", "itera_apud_requires_shaped_iterable") => {
            DiagnosticId::ForLoopApudRequiresShapedIterable
        }
        ("SEM010", "itera_campi_binder_requires_let") => {
            DiagnosticId::ForLoopCampiBinderRequiresLet
        }
        ("SEM010", "itera_campi_field_unmatched") => DiagnosticId::ForLoopCampiFieldUnmatched,
        ("SEM010", "itera_campi_lockstep_unsupported") => {
            DiagnosticId::ForLoopCampiLockstepUnsupported
        }
        ("SEM010", "itera_campi_requires_record_or_genus") => {
            DiagnosticId::ForLoopCampiRequiresRecordOrClass
        }
        ("SEM010", "itera_campi_requires_single_apud") => {
            DiagnosticId::ForLoopCampiRequiresSingleApud
        }
        ("SEM010", "itera_campi_structure_unresolved") => {
            DiagnosticId::ForLoopCampiStructureUnresolved
        }
        ("SEM010", "itera_campi_template_call_unresolved") => {
            DiagnosticId::ForLoopCampiTemplateCallUnresolved
        }
        ("SEM010", "itera_lockstep_at_coordinate_cardinality") => {
            DiagnosticId::ForLoopLockstepAtCoordinateCardinality
        }
        ("SEM010", "itera_lockstep_length_mismatch") => DiagnosticId::ForLoopLockstepLengthMismatch,
        ("SEM010", "itera_lockstep_length_unproven") => DiagnosticId::ForLoopLockstepLengthUnproven,
        ("SEM010", "itera_lockstep_map_or_set_unsupported") => {
            DiagnosticId::ForLoopLockstepMapOrSetUnsupported
        }
        ("SEM010", "itera_lockstep_source_binder_arity_mismatch") => {
            DiagnosticId::ForLoopLockstepSourceBinderArityMismatch
        }
        ("SEM010", "itera_lockstep_source_requires_lista") => {
            DiagnosticId::ForLoopLockstepSourceRequiresList
        }
        ("SEM010", "itera_lockstep_tensor_shape_unproven") => {
            DiagnosticId::ForLoopLockstepTensorShapeUnproven
        }
        ("SEM010", "itera_range_extent_binder_shadowing") => {
            DiagnosticId::ForLoopRangeExtentBinderShadowing
        }
        ("SEM010", "itera_range_mixed_source") => DiagnosticId::ForLoopRangeMixedSource,
        ("SEM010", "itera_range_source_binder_arity_mismatch") => {
            DiagnosticId::ForLoopRangeSourceBinderArityMismatch
        }
        ("SEM010", "itera_source_not_iterable") => DiagnosticId::ForLoopSourceNotIterable,
        ("SEM010", "json_map_key_must_be_textus") => DiagnosticId::JsonMapKeyMustBeString,
        ("SEM010", "json_nested_value_requires_valor") => {
            DiagnosticId::JsonNestedValueRequiresValor
        }
        ("SEM010", "json_value_type_mismatch") => DiagnosticId::JsonValueTypeMismatch,
        ("SEM010", "kernel_slice_unproven") => DiagnosticId::KernelSliceUnprovenTypeMismatch,
        ("SEM010", "leaf_unsupported_on_target") => DiagnosticId::LeafUnsupportedOnTarget,
        ("SEM010", "ledger_operation_not_implemented") => {
            DiagnosticId::LedgerOperationNotImplemented
        }
        ("SEM010", "ledger_type_unsupported_on_target") => {
            DiagnosticId::LedgerTypeUnsupportedOnTarget
        }
        ("SEM010", "live_tuus_cursor_call_arg") => DiagnosticId::LiveTuusCursorCallArg,
        ("SEM010", "live_tuus_cursor_conversio") => DiagnosticId::LiveTuusCursorConversion,
        ("SEM010", "live_tuus_cursor_copy") => DiagnosticId::LiveTuusCursorCopy,
        ("SEM010", "live_tuus_cursor_direct_initializer") => {
            DiagnosticId::LiveTuusCursorDirectInitializer
        }
        ("SEM010", "live_tuus_cursor_reassign") => DiagnosticId::LiveTuusCursorReassign,
        ("SEM010", "live_tuus_cursor_return") => DiagnosticId::LiveTuusCursorReturn,
        ("SEM010", "live_tuus_cursor_struct") => DiagnosticId::LiveTuusCursorStruct,
        ("SEM010", "live_tuus_cursor_value") => DiagnosticId::LiveTuusCursorValue,
        ("SEM010", "main_exit_out_of_range") => DiagnosticId::MainExitOutOfRange,
        ("SEM010", "main_exit_requires_integer") => DiagnosticId::MainExitRequiresInteger,
        ("SEM010", "map_index_type_mismatch") => DiagnosticId::MapIndexTypeMismatch,
        ("SEM010", "map_key_type_mismatch") => DiagnosticId::MapKeyTypeMismatch,
        ("SEM010", "map_spread_key_type_mismatch") => DiagnosticId::MapSpreadKeyTypeMismatch,
        ("SEM010", "map_spread_value_type_mismatch") => DiagnosticId::MapSpreadValueTypeMismatch,
        ("SEM010", "map_value_type_mismatch") => DiagnosticId::MapValueTypeMismatch,
        ("SEM010", "matmul_argument_rank_must_be_two") => DiagnosticId::MatmulArgumentRankMustBeTwo,
        ("SEM010", "matmul_argument_shape_must_be_tuple") => {
            DiagnosticId::MatmulArgumentShapeMustBeTuple
        }
        ("SEM010", "matmul_receiver_rank_must_be_two") => DiagnosticId::MatmulReceiverRankMustBeTwo,
        ("SEM010", "matmul_receiver_shape_must_be_tuple") => {
            DiagnosticId::MatmulReceiverShapeMustBeTuple
        }
        ("SEM010", "matrix_incomplete") => DiagnosticId::SemanticMatrixIncomplete010,
        ("SEM010", "matrix_missing_figura") => DiagnosticId::SemanticMatrixMissingShape010,
        ("SEM010", "matrix_shape_two_dim") => DiagnosticId::SemanticMatrixShapeTwoDim010,
        ("SEM010", "membership_operand_type_mismatch") => {
            DiagnosticId::MembershipOperandTypeMismatch
        }
        ("SEM010", "membership_operand_unresolved") => DiagnosticId::MembershipOperandUnresolved,
        ("SEM010", "membership_over_text") => DiagnosticId::MembershipOverText,
        ("SEM010", "membership_requires_collection") => DiagnosticId::MembershipRequiresCollection,
        ("SEM010", "mut_argument_type_mismatch") => DiagnosticId::MutArgumentTypeMismatch,
        ("SEM010", "network_server_route_refused_by_policy") => {
            DiagnosticId::NetworkServerRouteRefusedByPolicy
        }
        ("SEM010", "nominal_ascription_not_provable") => DiagnosticId::NominalAscriptionNotProvable,
        ("SEM010", "numeric_arithmetic_operands_identical") => {
            DiagnosticId::SemanticNumericArithmeticOperandsIdentical
        }
        ("SEM010", "numeric_operand_required") => DiagnosticId::SemanticNumericOperandRequired,
        ("SEM010", "numeric_operands_required") => DiagnosticId::SemanticNumericOperandsRequired,
        ("SEM010", "numerus_literal_out_of_range") => DiagnosticId::IntLiteralOutOfRange,
        ("SEM010", "octeti_index_out_of_bounds") => DiagnosticId::BytesIndexOutOfBounds,
        ("SEM010", "optional_into_plain_cell") => DiagnosticId::OptionalIntoPlainCell,
        ("SEM010", "or_pattern_binding_mismatch") => DiagnosticId::OrPatternBindingMismatch,
        ("SEM010", "parameter_default_type_mismatch") => DiagnosticId::ParameterDefaultTypeMismatch,
        ("SEM010", "pattern_type_mismatch") => DiagnosticId::PatternTypeMismatch,
        ("SEM010", "power_exponent_negative") => DiagnosticId::PowerExponentNegative,
        ("SEM010", "pure_async_forbidden") => DiagnosticId::PureAsyncForbidden,
        ("SEM010", "pure_capture_mutation_forbidden") => DiagnosticId::PureCaptureMutationForbidden,
        ("SEM010", "pure_host_effect_forbidden") => DiagnosticId::PureHostEffectForbidden,
        ("SEM010", "pure_impure_call_forbidden") => DiagnosticId::PureImpureCallForbidden,
        ("SEM010", "range_operand_type_mismatch") => DiagnosticId::RangeOperandTypeMismatch,
        ("SEM010", "range_step_must_be_numeric") => DiagnosticId::SemanticRangeStepMustBeNumeric,
        ("SEM010", "ranged_list_target_unsupported") => DiagnosticId::RangedListTargetUnsupported,
        ("SEM010", "ranged_policy_target_unsupported") => {
            DiagnosticId::RangedPolicyTargetUnsupported
        }
        ("SEM010", "readonly_mut_param_forbidden") => DiagnosticId::ReadonlyMutParamForbidden,
        ("SEM010", "readonly_mutation_forbidden") => DiagnosticId::ReadonlyMutationForbidden,
        ("SEM010", "reddet_requires_async_function") => DiagnosticId::ReddetRequiresAsyncFunction,
        ("SEM010", "reducta_binder_conversio_unsupported") => {
            DiagnosticId::ReductionBinderConversionUnsupported
        }
        ("SEM010", "reducta_body_context") => DiagnosticId::ReductionBodyContext,
        ("SEM010", "reducta_body_effect") => DiagnosticId::ReductionBodyEffect,
        ("SEM010", "reducta_body_forbids_cape") => DiagnosticId::ReductionBodyForbidsCatch,
        ("SEM010", "reducta_body_forbids_cede") => DiagnosticId::ReductionBodyForbidsYield,
        ("SEM010", "reducta_body_forbids_iace") => DiagnosticId::ReductionBodyForbidsThrow,
        ("SEM010", "reducta_body_forbids_rumpe") => DiagnosticId::ReductionBodyForbidsBreak,
        ("SEM010", "reducta_body_requires_single_redde") => {
            DiagnosticId::ReductionBodyRequiresSingleReturn
        }
        ("SEM010", "reducta_carry_bare_return") => DiagnosticId::ReductionCarryBareReturn,
        ("SEM010", "reducta_carry_break_refused") => DiagnosticId::ReductionCarryBreakRefused,
        ("SEM010", "reducta_carry_continue_refused") => DiagnosticId::ReductionCarryContinueRefused,
        ("SEM010", "reducta_carry_next_type") => DiagnosticId::ReductionCarryNextType,
        ("SEM010", "reducta_carry_term_type_mismatch") => {
            DiagnosticId::ReductionCarryTermTypeMismatch
        }
        ("SEM010", "reducta_filum_requires_body") => DiagnosticId::ReductionLaneRequiresBody,
        ("SEM010", "reducta_filum_requires_nucleum_kernel") => {
            DiagnosticId::ReductionLaneRequiresKernelKernel
        }
        ("SEM010", "reducta_first_requires_body") => DiagnosticId::ReductionFirstRequiresBody,
        ("SEM010", "reducta_group_cells_may_be_empty") => {
            DiagnosticId::ReductionGroupCellsMayBeEmpty
        }
        ("SEM010", "reducta_group_extent_unknown") => DiagnosticId::ReductionGroupExtentUnknown,
        ("SEM010", "reducta_group_key_not_integer") => DiagnosticId::ReductionGroupKeyNotInteger,
        ("SEM010", "reducta_group_keys_not_literal") => DiagnosticId::ReductionGroupKeysNotLiteral,
        ("SEM010", "reducta_group_op_unsupported") => DiagnosticId::ReductionGroupOpUnsupported,
        ("SEM010", "reducta_group_rank_mismatch") => DiagnosticId::ReductionGroupRankMismatch,
        ("SEM010", "reducta_group_requires_apud") => DiagnosticId::ReductionGroupRequiresApud,
        ("SEM010", "reducta_identity_not_applicable") => {
            DiagnosticId::ReductionIdentityNotApplicable
        }
        ("SEM010", "reducta_identity_type_mismatch") => DiagnosticId::ReductionIdentityTypeMismatch,
        ("SEM010", "reducta_lockstep_shape_unproven") => {
            DiagnosticId::ReductionLockstepShapeUnproven
        }
        ("SEM010", "reducta_nullable_result_requires_coalesce") => {
            DiagnosticId::ReductionNullableResultRequiresCoalesce
        }
        ("SEM010", "reducta_prelude_raw_binder_aliases_authored") => {
            DiagnosticId::ReductionPreludeRawBinderAliasesAuthored
        }
        ("SEM010", "reducta_prelude_requires_authored_final_binder") => {
            DiagnosticId::ReductionPreludeRequiresAuthoredFinalBinder
        }
        ("SEM010", "reducta_prelude_requires_initialized_local") => {
            DiagnosticId::ReductionPreludeRequiresInitializedLocal
        }
        ("SEM010", "reducta_prelude_requires_raw_binder") => {
            DiagnosticId::ReductionPreludeRequiresRawBinder
        }
        ("SEM010", "reducta_prelude_requires_term") => DiagnosticId::ReductionPreludeRequiresTerm,
        ("SEM010", "reducta_range_source_apud") => DiagnosticId::ReductionRangeSourceApud,
        ("SEM010", "reducta_range_source_filum") => DiagnosticId::ReductionRangeSourceLane,
        ("SEM010", "reducta_range_source_grouped") => DiagnosticId::ReductionRangeSourceGrouped,
        ("SEM010", "reducta_range_source_positional") => {
            DiagnosticId::ReductionRangeSourcePositional
        }
        ("SEM010", "reducta_range_source_requires_body") => {
            DiagnosticId::ReductionRangeSourceRequiresBody
        }
        ("SEM010", "reducta_requires_shaped_iterable") => {
            DiagnosticId::ReductionRequiresShapedIterable
        }
        ("SEM010", "reducta_stop_in_closure") => DiagnosticId::ReductionStopInClosure,
        ("SEM010", "reducta_stop_in_filum") => DiagnosticId::ReductionStopInLane,
        ("SEM010", "reducta_stop_outside_carried") => DiagnosticId::ReductionStopOutsideCarried,
        ("SEM010", "reducta_term_type_non_scalar") => DiagnosticId::ReductionTermTypeNotScalar,
        ("SEM010", "reducta_term_type_not_bool") => DiagnosticId::ReductionTermTypeNotBool,
        ("SEM010", "reducta_unknown_operator") => DiagnosticId::ReductionUnknownOperator,
        ("SEM010", "regex_conversion_operand_type_mismatch") => {
            DiagnosticId::RegexConversionOperandTypeMismatch
        }
        ("SEM010", "return_in_thread_body") => DiagnosticId::ReturnInThreadBody,
        ("SEM010", "return_thread_in_nested_body") => DiagnosticId::ReturnThreadInNestedBody,
        ("SEM010", "return_thread_lowering_pending") => DiagnosticId::ReturnThreadLoweringPending,
        ("SEM010", "return_thread_outside_lane") => DiagnosticId::ReturnThreadOutsideLane,
        ("SEM010", "return_thread_with_value") => DiagnosticId::ReturnThreadWithValue,
        ("SEM010", "return_type_mismatch") => DiagnosticId::ReturnTypeMismatch,
        ("SEM010", "runtime_extent_fixed_call_unsupported") => {
            DiagnosticId::RuntimeExtentFixedCallUnsupported
        }
        ("SEM010", "scalar_text_operands_required") => {
            DiagnosticId::SemanticScalarTextOperandsRequired
        }
        ("SEM010", "scan_exclusive_extremum_unsupported") => {
            DiagnosticId::ScanExclusiveExtremumUnsupported
        }
        ("SEM010", "scan_group_domain_unbounded") => DiagnosticId::ScanGroupDomainUnbounded,
        ("SEM010", "scan_group_key_not_integer") => DiagnosticId::ScanGroupKeyNotInteger,
        ("SEM010", "scan_group_keys_not_literal") => DiagnosticId::ScanGroupKeysNotLiteral,
        ("SEM010", "scan_operator_unsupported") => DiagnosticId::ScanOperatorUnsupported,
        ("SEM010", "scan_requires_shaped_iterable") => DiagnosticId::ScanRequiresShapedIterable,
        ("SEM010", "scan_term_type_non_scalar") => DiagnosticId::ScanTermTypeNotScalar,
        ("SEM010", "scan_term_type_not_bool") => DiagnosticId::ScanTermTypeNotBool,
        ("SEM010", "scan_thread_requires_nucleum_kernel") => {
            DiagnosticId::ScanThreadRequiresKernelKernel
        }
        ("SEM010", "scan_unknown_operator") => DiagnosticId::ScanUnknownOperator,
        ("SEM010", "sermo_reply_type_mismatch") => DiagnosticId::StreamReplyTypeMismatch,
        ("SEM010", "sermo_type_arguments_mismatch") => DiagnosticId::StreamTypeArgumentsMismatch,
        ("SEM010", "sermo_typed_from_untyped") => DiagnosticId::StreamTypedFromUntyped,
        ("SEM010", "sermo_view_type_mismatch") => DiagnosticId::StreamViewTypeMismatch,
        ("SEM010", "shift_count_negative") => DiagnosticId::ShiftCountNegative,
        ("SEM010", "sink_into_item_type_mismatch") => DiagnosticId::SinkIntoItemTypeMismatch,
        ("SEM010", "softmax_axis_not_last") => DiagnosticId::SoftmaxAxisNotLast,
        ("SEM010", "sort_body_requires_redde") => DiagnosticId::SortBodyRequiresReturn,
        ("SEM010", "sort_key_unordered") => DiagnosticId::SortKeyUnordered,
        ("SEM010", "sort_ref_requires_map") => DiagnosticId::SortRefRequiresMap,
        ("SEM010", "sort_source_not_collection") => DiagnosticId::SortSourceNotCollection,
        ("SEM010", "sort_source_unordered") => DiagnosticId::SortSourceUnordered,
        ("SEM010", "sort_tensor_unsupported") => DiagnosticId::SortTensorUnsupported,
        ("SEM010", "sort_unknown_direction") => DiagnosticId::SortUnknownDirection,
        ("SEM010", "sparsa_incomplete") => DiagnosticId::SemanticSparsaIncomplete010,
        ("SEM010", "sparsa_missing_figura") => DiagnosticId::SemanticSparsaMissingShape010,
        ("SEM010", "store_constant_out_of_range") => DiagnosticId::StoreConstantOutOfRange,
        ("SEM010", "stream_ad_opener_type_mismatch") => DiagnosticId::StreamAdOpenerTypeMismatch,
        ("SEM010", "string_operands_required") => DiagnosticId::SemanticStringOperandsRequired,
        ("SEM010", "tabula_key_not_hashable") => DiagnosticId::MapKeyNotHashable,
        ("SEM010", "tacebit_requires_async_context") => DiagnosticId::TacebitRequiresAsyncContext,
        ("SEM010", "tensor_coalesce_element_nullable_required") => {
            DiagnosticId::TensorCoalesceElementNullableRequired
        }
        ("SEM010", "tensor_coalesce_requires_each") => DiagnosticId::TensorCoalesceRequiresEach,
        ("SEM010", "tensor_edge_policy_marker_not_runtime_value") => {
            DiagnosticId::TensorEdgePolicyMarkerNotRuntimeValue
        }
        ("SEM010", "tensor_formata_element_count_mismatch") => {
            DiagnosticId::TensorFormataElementCountMismatch
        }
        ("SEM010", "tensor_formata_element_type_mismatch") => {
            DiagnosticId::TensorFormataElementTypeMismatch
        }
        ("SEM010", "tensor_incomplete") => DiagnosticId::SemanticTensorIncomplete010,
        ("SEM010", "tensor_missing_figura") => DiagnosticId::SemanticTensorMissingShape010,
        ("SEM010", "trap_member_type_mismatch") => DiagnosticId::TrapMemberTypeMismatch,
        ("SEM010", "tuple_index_out_of_bounds") => DiagnosticId::TupleIndexOutOfBounds,
        ("SEM010", "unbounded_range_inclusive_refused") => {
            DiagnosticId::UnboundedRangeInclusiveRefused
        }
        ("SEM010", "unbounded_range_outside_loop") => DiagnosticId::UnboundedRangeOutsideLoop,
        ("SEM010", "unbounded_range_thread_refused") => DiagnosticId::UnboundedRangeThreadRefused,
        ("SEM010", "variant_pattern_scrutinee_mismatch") => {
            DiagnosticId::VariantPatternScrutineeMismatch
        }
        ("SEM010", "vector_element_type_mismatch") => DiagnosticId::VectorElementTypeMismatch,
        ("SEM010", "vector_incomplete") => DiagnosticId::VectorIncomplete,
        ("SEM010", "vector_missing_width") => DiagnosticId::VectorMissingWidth,
        ("SEM011", "aggregate_equality_scalar_operand") => {
            DiagnosticId::AggregateEqualityScalarOperand
        }
        ("SEM011", "aggregate_equality_shape_mismatch") => {
            DiagnosticId::AggregateEqualityShapeMismatch
        }
        ("SEM011", "aggregate_mask_not_truth_value") => DiagnosticId::AggregateMaskNotTruthValue,
        ("SEM011", "approx_requires_numeric_operands") => {
            DiagnosticId::ApproxRequiresNumericOperands
        }
        ("SEM011", "argument_type_mismatch") => DiagnosticId::SemanticArgumentTypeMismatch011,
        ("SEM011", "array_index_must_be_numerus") => DiagnosticId::ArrayIndexMustBeInt,
        ("SEM011", "array_spread_requires_lista") => DiagnosticId::ArraySpreadRequiresList,
        ("SEM011", "ascii_literal_invalid_escape") => DiagnosticId::AsciiLiteralInvalidEscape,
        ("SEM011", "ascii_literal_non_ascii_scalar") => DiagnosticId::AsciiLiteralNotAsciiScalar,
        ("SEM011", "ascii_literal_template_application") => {
            DiagnosticId::AsciiLiteralTemplateApplication
        }
        ("SEM011", "ascii_literal_too_long") => DiagnosticId::AsciiLiteralTooLong,
        ("SEM011", "ascii_literal_unescaped_control") => DiagnosticId::AsciiLiteralUnescapedControl,
        ("SEM011", "atomic_method_requires_atomic_receiver") => {
            DiagnosticId::AtomicMethodRequiresAtomicReceiver
        }
        ("SEM011", "attention_cached_pending") => DiagnosticId::AttentionCachedPending,
        ("SEM011", "attention_element_unsupported") => DiagnosticId::AttentionElementUnsupported,
        ("SEM011", "attention_policy_unknown") => DiagnosticId::AttentionPolicyUnknown,
        ("SEM011", "attention_shape_unsupported") => DiagnosticId::AttentionShapeUnsupported,
        ("SEM011", "bits_arithmetic_refused") => DiagnosticId::BitsArithmeticRefused,
        ("SEM011", "bits_operand_mismatch") => DiagnosticId::BitsOperandMismatch,
        ("SEM011", "bits_param_default_not_bits") => DiagnosticId::BitsParamDefaultNotBits,
        ("SEM011", "bits_param_type_arg_not_bits") => DiagnosticId::BitsParamTypeArgNotBits,
        ("SEM011", "bitwise_method_requires_numerus_receiver") => {
            DiagnosticId::BitwiseMethodRequiresIntReceiver
        }
        ("SEM011", "boolean_operand_required") => DiagnosticId::SemanticBooleanOperandRequired011,
        ("SEM011", "boolean_operands_required") => DiagnosticId::SemanticBooleanOperandsRequired011,
        ("SEM011", "bracket_range_static_bounds_required") => {
            DiagnosticId::BracketRangeStaticBoundsRequired
        }
        ("SEM011", "call_default_on_infallible_call") => DiagnosticId::CallDefaultOnInfallibleCall,
        ("SEM011", "coalesce_on_failable_call") => DiagnosticId::CoalesceOnFailableCall,
        ("SEM011", "common_type_mismatch") => DiagnosticId::CommonTypeMismatchOperand,
        ("SEM011", "complex_constructor_arity") => DiagnosticId::ComplexConstructorArity,
        ("SEM011", "complex_field_duplicate") => DiagnosticId::ComplexFieldDuplicate,
        ("SEM011", "complex_operand_mismatch") => DiagnosticId::ComplexOperandMismatch,
        ("SEM011", "complex_operator_refused") => DiagnosticId::ComplexOperatorRefused,
        ("SEM011", "complex_ordering_refused") => DiagnosticId::ComplexOrderingRefused,
        ("SEM011", "condition_must_be_bivalens") => DiagnosticId::ConditionMustBeBool,
        ("SEM011", "densata_requires_sparsa_receiver") => {
            DiagnosticId::DensataRequiresSparsaReceiver
        }
        ("SEM011", "deref_requires_reference") => DiagnosticId::DerefRequiresReference,
        ("SEM011", "directional_view_method_type_args") => {
            DiagnosticId::DirectionalViewMethodTypeArgs
        }
        ("SEM011", "dynamic_callee_type_args") => DiagnosticId::DynamicCalleeTypeArgs,
        ("SEM011", "dynamic_receiver_method_type_args") => {
            DiagnosticId::DynamicReceiverMethodTypeArgs
        }
        ("SEM011", "elementwise_division_requires_glyph") => {
            DiagnosticId::ElementwiseDivisionRequiresGlyph
        }
        ("SEM011", "elementwise_remainder_requires_scalar") => {
            DiagnosticId::ElementwiseRemainderRequiresScalar
        }
        ("SEM011", "est_finite_requires_float") => DiagnosticId::IsFiniteRequiresFloat,
        ("SEM011", "est_infinite_requires_float") => DiagnosticId::IsInfiniteRequiresFloat,
        ("SEM011", "est_nan_requires_float") => DiagnosticId::IsNanRequiresFloat,
        ("SEM011", "est_value_rhs") => DiagnosticId::IsValueRhs,
        ("SEM011", "explicit_union_type_arg_unsupported") => {
            DiagnosticId::ExplicitUnionTypeArgUnsupported
        }
        ("SEM011", "extend_requires_plain_list") => DiagnosticId::ExtendRequiresPlainList,
        ("SEM011", "failable_call_conversion_absent") => DiagnosticId::FailableCallConversionAbsent,
        ("SEM011", "failable_call_requires_handler") => DiagnosticId::FailableCallRequiresHandler,
        ("SEM011", "failable_conversio_requires_handler") => {
            DiagnosticId::FailableConversionRequiresHandler
        }
        ("SEM011", "float_param_default_not_float") => DiagnosticId::FloatParamDefaultNotFloat,
        ("SEM011", "float_param_type_arg_not_float") => DiagnosticId::FloatParamTypeArgNotFloat,
        ("SEM011", "format_spec_malformed") => DiagnosticId::FormatSpecMalformed,
        ("SEM011", "format_spec_part_invalid") => DiagnosticId::FormatSpecPartInvalid,
        ("SEM011", "format_spec_preset_not_allowed") => DiagnosticId::FormatSpecPresetNotAllowed,
        ("SEM011", "format_spec_preset_required") => DiagnosticId::FormatSpecPresetRequired,
        ("SEM011", "format_type_unsupported") => DiagnosticId::FormatTypeUnsupported,
        ("SEM011", "generic_policy_arg_invalid") => DiagnosticId::GenericPolicyArgInvalid,
        ("SEM011", "generic_policy_arg_required") => DiagnosticId::GenericPolicyArgRequired,
        ("SEM011", "generic_type_arg_bound") => DiagnosticId::GenericTypeArgBound,
        ("SEM011", "generic_type_arg_domain") => DiagnosticId::GenericTypeArgDomain,
        ("SEM011", "generic_type_arg_sort") => DiagnosticId::GenericTypeArgSort,
        ("SEM011", "glyph_cross_width_mismatch") => DiagnosticId::GlyphCrossWidthMismatch,
        ("SEM011", "glyph_cross_width_three_required") => {
            DiagnosticId::GlyphCrossWidthThreeRequired
        }
        ("SEM011", "glyph_element_type_mismatch") => DiagnosticId::GlyphElementTypeMismatch,
        ("SEM011", "glyph_hadamard_shapes_mismatch") => DiagnosticId::GlyphHadamardShapesMismatch,
        ("SEM011", "glyph_inner_dim_mismatch") => DiagnosticId::GlyphInnerDimMismatch,
        ("SEM011", "glyph_op_numeric_element_required") => {
            DiagnosticId::GlyphOpNumericElementRequired
        }
        ("SEM011", "glyph_operands_unsupported") => DiagnosticId::GlyphOperandsUnsupported,
        ("SEM011", "glyph_rounding_tensor_unsupported") => {
            DiagnosticId::GlyphRoundingTensorUnsupported
        }
        ("SEM011", "glyph_scalar_operand") => DiagnosticId::GlyphScalarOperand,
        ("SEM011", "glyph_static_shape_required") => DiagnosticId::GlyphStaticShapeRequired,
        ("SEM011", "glyph_transpose_operands_unsupported") => {
            DiagnosticId::GlyphTransposeOperandsUnsupported
        }
        ("SEM011", "glyph_transpose_rank1_no_row_column_distinction") => {
            DiagnosticId::GlyphTransposeRank1NoRowColumnDistinction
        }
        ("SEM011", "glyph_transpose_static_rank_required") => {
            DiagnosticId::GlyphTransposeStaticRankRequired
        }
        ("SEM011", "glyph_transpose_suffix_takes_no_arguments") => {
            DiagnosticId::GlyphTransposeSuffixTakesNoArguments
        }
        ("SEM011", "gpu_builtin_device_function_required") => {
            DiagnosticId::GpuBuiltinDeviceFunctionRequired
        }
        ("SEM011", "gpu_builtin_type_args") => DiagnosticId::GpuBuiltinTypeArgs,
        ("SEM011", "index_provably_out_of_bounds") => DiagnosticId::IndexProvablyOutOfBounds,
        ("SEM011", "index_range_not_contained") => DiagnosticId::IndexRangeNotContained,
        ("SEM011", "indexing_requires_array_or_map") => DiagnosticId::IndexingRequiresArrayOrMap,
        ("SEM011", "inferred_callee_type_args") => DiagnosticId::InferredCalleeTypeArgs,
        ("SEM011", "instans_ordering_operands_required") => {
            DiagnosticId::SemanticInstansOrderingOperandsRequired011
        }
        ("SEM011", "int_bit_width_out_of_range") => DiagnosticId::IntBitWidthOutOfRange,
        ("SEM011", "integer_operand_required") => DiagnosticId::SemanticIntegerOperandRequired011,
        ("SEM011", "integer_operands_required") => DiagnosticId::SemanticIntegerOperandsRequired011,
        ("SEM011", "integer_param_true_division_refused") => {
            DiagnosticId::IntegerParamTrueDivisionRefused
        }
        ("SEM011", "interval_bound_single_scalar") => DiagnosticId::IntervalBoundSingleScalar,
        ("SEM011", "intervallum_bound_required") => DiagnosticId::SemanticIntervalBoundRequired011,
        ("SEM011", "intervallum_helper_bound_unsupported") => {
            DiagnosticId::IntervalHelperBoundUnsupported
        }
        ("SEM011", "intervallum_longitudo_bound") => DiagnosticId::IntervalLongitudoBound,
        ("SEM011", "into_pair_undefined") => DiagnosticId::IntoPairUndefined,
        ("SEM011", "intrinsic_method_type_args") => DiagnosticId::IntrinsicMethodTypeArgs,
        ("SEM011", "json_duplicate_key") => DiagnosticId::JsonDuplicateKey,
        ("SEM011", "kernel_float_widening_requires_conversion") => {
            DiagnosticId::KernelFloatWideningRequiresConversion
        }
        ("SEM011", "kernel_slice_unproven") => DiagnosticId::KernelSliceUnproven,
        ("SEM011", "ldexp_exponent_must_be_integer") => DiagnosticId::LdexpExponentMustBeInteger,
        ("SEM011", "lista_bits_whole_equality_only") => DiagnosticId::ListBitsWholeEqualityOnly,
        ("SEM011", "lista_capacity_mismatch") => DiagnosticId::ListCapacityMismatch,
        ("SEM011", "lista_decimal_element_unsupported") => {
            DiagnosticId::ListDecimalElementUnsupported
        }
        ("SEM011", "lista_divide_requires_glyph") => DiagnosticId::ListDivideRequiresGlyph,
        ("SEM011", "lista_multiply_requires_glyph") => DiagnosticId::ListMultiplyRequiresGlyph,
        ("SEM011", "lista_scalar_required") => DiagnosticId::ListScalarRequired,
        ("SEM011", "loop_collection_shape_change") => DiagnosticId::LoopCollectionShapeChange,
        ("SEM011", "matrix_arithmetic_numeric_element_required") => {
            DiagnosticId::MatrixArithmeticNumericElementRequired
        }
        ("SEM011", "matrix_multiply_requires_glyph") => DiagnosticId::MatrixMultiplyRequiresGlyph,
        ("SEM011", "method_call_type_args") => DiagnosticId::MethodCallTypeArgs,
        ("SEM011", "nucleum_fragment_context") => DiagnosticId::KernelFragmentContext,
        ("SEM011", "nucleum_fragment_cycle") => DiagnosticId::KernelFragmentCycle,
        ("SEM011", "nucleum_fragment_effect") => DiagnosticId::KernelFragmentEffect,
        ("SEM011", "nucleum_fragment_expansion") => DiagnosticId::KernelFragmentExpansion,
        ("SEM011", "nucleum_fragment_throw_caller") => DiagnosticId::KernelFragmentThrowCaller,
        ("SEM011", "nucleum_fragment_type") => DiagnosticId::KernelFragmentType,
        ("SEM011", "nucleum_lane_fragment_clash") => DiagnosticId::KernelLaneFragmentClash,
        ("SEM011", "numeric_arithmetic_operands_identical") => {
            DiagnosticId::SemanticNumericArithmeticOperandsIdentical011
        }
        ("SEM011", "numeric_family_crossing_requires_conversio") => {
            DiagnosticId::NumericFamilyCrossingRequiresConversion
        }
        ("SEM011", "numeric_lista_elements_required") => DiagnosticId::NumericListElementsRequired,
        ("SEM011", "numeric_lista_operator_law") => DiagnosticId::NumericListOperatorLaw,
        ("SEM011", "numeric_operand_required") => DiagnosticId::SemanticNumericOperandRequired011,
        ("SEM011", "numeric_operands_required") => DiagnosticId::SemanticNumericOperandsRequired011,
        ("SEM011", "numeric_param_cross_module_unspecialized") => {
            DiagnosticId::NumericParamCrossModuleUnspecialized
        }
        ("SEM011", "numeric_queue_stack_operator_law") => {
            DiagnosticId::NumericQueueStackOperatorLaw
        }
        ("SEM011", "numeric_value_equality_operands_required") => {
            DiagnosticId::NumericValueEqualityOperandsRequired
        }
        ("SEM011", "object_field_requires_value") => DiagnosticId::ObjectFieldRequiresValue,
        ("SEM011", "object_spread_requires_tabula") => DiagnosticId::ObjectSpreadRequiresMap,
        ("SEM011", "octeti_index_must_be_numerus_or_range") => {
            DiagnosticId::BytesIndexMustBeIntOrRange
        }
        ("SEM011", "octeti_literal_invalid_character") => {
            DiagnosticId::BytesLiteralInvalidCharacter
        }
        ("SEM011", "octeti_literal_odd_digit_count") => DiagnosticId::BytesLiteralOddDigitCount,
        ("SEM011", "octeti_literal_template_application") => {
            DiagnosticId::BytesLiteralTemplateApplication
        }
        ("SEM011", "ordering_operands_differ") => DiagnosticId::OrderingOperandsDiffer,
        ("SEM011", "ordina_key_not_ordered") => DiagnosticId::OrdinaKeyNotOrdered,
        ("SEM011", "ordina_policy_invalid") => DiagnosticId::OrdinaPolicyInvalid,
        ("SEM011", "page_param_default_not_page") => DiagnosticId::PageParamDefaultNotPage,
        ("SEM011", "page_param_type_arg_not_page") => DiagnosticId::PageParamTypeArgNotPage,
        ("SEM011", "pages_arithmetic_refused") => DiagnosticId::PagesArithmeticRefused,
        ("SEM011", "pages_count_out_of_range") => DiagnosticId::PagesCountOutOfRange,
        ("SEM011", "pages_operand_mismatch") => DiagnosticId::PagesOperandMismatch,
        ("SEM011", "pages_ordering_refused") => DiagnosticId::PagesOrderingRefused,
        ("SEM011", "pages_shift_refused") => DiagnosticId::PagesShiftRefused,
        ("SEM011", "policy_arg_outside_domain") => DiagnosticId::PolicyArgOutsideDomain,
        ("SEM011", "policy_dispatch_pattern_invalid") => DiagnosticId::PolicyDispatchPatternInvalid,
        ("SEM011", "policy_dispatch_requires_domain") => DiagnosticId::PolicyDispatchRequiresDomain,
        ("SEM011", "policy_domain_duplicate_member") => DiagnosticId::PolicyDomainDuplicateMember,
        ("SEM011", "policy_domain_not_subset") => DiagnosticId::PolicyDomainNotSubset,
        ("SEM011", "policy_float_family_mismatch") => DiagnosticId::PolicyFloatFamilyMismatch,
        ("SEM011", "postfix_inc_dec_numerus_operand") => DiagnosticId::PostfixIncDecIntOperand,
        ("SEM011", "queue_stack_divide_requires_glyph") => {
            DiagnosticId::QueueStackDivideRequiresGlyph
        }
        ("SEM011", "queue_stack_multiply_requires_glyph") => {
            DiagnosticId::QueueStackMultiplyRequiresGlyph
        }
        ("SEM011", "range_operand_must_be_numeric") => DiagnosticId::RangeOperandMustBeNumeric,
        ("SEM011", "range_step_must_be_numeric") => DiagnosticId::SemanticRangeStepMustBeNumeric011,
        ("SEM011", "range_step_not_positive") => DiagnosticId::RangeStepNotPositive,
        ("SEM011", "ranged_list_length_out_of_range") => DiagnosticId::RangedListLengthOutOfRange,
        ("SEM011", "rope_dim_required") => DiagnosticId::RopeDimRequired,
        ("SEM011", "rope_generic_arity") => DiagnosticId::RopeGenericArity,
        ("SEM011", "rope_generic_order") => DiagnosticId::RopeGenericOrder,
        ("SEM011", "rope_half_retired") => DiagnosticId::RopeHalfRetired,
        ("SEM011", "rope_policy_invalid") => DiagnosticId::RopePolicyInvalid,
        ("SEM011", "rope_value_arity") => DiagnosticId::RopeValueArity,
        ("SEM011", "same_width_integer_operands_required") => {
            DiagnosticId::SameWidthIntegerOperandsRequired
        }
        ("SEM011", "scalar_text_operands_required") => {
            DiagnosticId::SemanticScalarTextOperandsRequired011
        }
        ("SEM011", "scatter_policy_invalid") => DiagnosticId::ScatterPolicyInvalid,
        ("SEM011", "sermo_resource_target_unsupported") => {
            DiagnosticId::StreamResourceTargetUnsupported
        }
        ("SEM011", "sermo_view_payload_type_arg_count") => {
            DiagnosticId::StreamViewPayloadTypeArgCount
        }
        ("SEM011", "signature_extent_bare_value_name") => {
            DiagnosticId::SignatureExtentBareValueName
        }
        ("SEM011", "signed_param_default_not_signed") => DiagnosticId::SignedParamDefaultNotSigned,
        ("SEM011", "signed_param_type_arg_not_signed") => DiagnosticId::SignedParamTypeArgNotSigned,
        ("SEM011", "size_lift_negative") => DiagnosticId::SizeLiftNegativeOperand,
        ("SEM011", "slice_view_requires_byte_list") => DiagnosticId::SliceViewRequiresByteList,
        ("SEM011", "slice_view_size_not_static") => DiagnosticId::SliceViewSizeNotStatic,
        ("SEM011", "slice_view_size_required") => DiagnosticId::SliceViewSizeRequired,
        ("SEM011", "slice_view_target_unsupported") => DiagnosticId::SliceViewTargetUnsupported,
        ("SEM011", "softmax_causal_retired") => DiagnosticId::SoftmaxCausalRetired,
        ("SEM011", "softmax_policy_invalid") => DiagnosticId::SoftmaxPolicyInvalid,
        ("SEM011", "sorted_key_retired") => DiagnosticId::SortedKeyRetired,
        ("SEM011", "string_operands_required") => DiagnosticId::SemanticStringOperandsRequired011,
        ("SEM011", "struct_computed_key_forbidden") => DiagnosticId::StructComputedKeyForbidden,
        ("SEM011", "template_application_type_args") => DiagnosticId::TemplateApplicationTypeArgs,
        ("SEM011", "tensor_approx_comparison_deferred") => {
            DiagnosticId::TensorApproxComparisonDeferred
        }
        ("SEM011", "tensor_arithmetic_numeric_element_required") => {
            DiagnosticId::TensorArithmeticNumericElementRequired
        }
        ("SEM011", "tensor_bracket_index_decimal_rejected") => {
            DiagnosticId::TensorBracketIndexDecimalRejected
        }
        ("SEM011", "tensor_bracket_index_integer_or_lista") => {
            DiagnosticId::TensorBracketIndexIntegerOrList
        }
        ("SEM011", "tensor_bracket_slot_integer_or_range") => {
            DiagnosticId::TensorBracketSlotIntegerOrRange
        }
        ("SEM011", "tensor_crea_retired") => DiagnosticId::TensorCreaRetired,
        ("SEM011", "tensor_creata_complete_type_arg_required") => {
            DiagnosticId::TensorCreataCompleteTypeArgRequired
        }
        ("SEM011", "tensor_edge_policy_marker_not_runtime_value") => {
            DiagnosticId::TensorEdgePolicyMarkerNotRuntimeValueOperand
        }
        ("SEM011", "shaped_compare_requires_shaped") => DiagnosticId::ShapedCompareRequiresShaped,
        ("SEM011", "shaped_compare_family_mismatch") => DiagnosticId::ShapedCompareFamilyMismatch,
        ("SEM011", "shaped_compare_numeric_element_required") => {
            DiagnosticId::ShapedCompareNumericElementRequired
        }
        ("SEM011", "shaped_compare_shape_mismatch") => DiagnosticId::ShapedCompareShapeMismatch,
        ("SEM011", "shaped_compare_element_type_mismatch") => {
            DiagnosticId::ShapedCompareElementTypeMismatch
        }
        ("SEM011", "tensor_edge_view_requires_resolution") => {
            DiagnosticId::TensorEdgeViewRequiresResolution
        }
        ("SEM011", "tensor_formata_complete_type_arg_required") => {
            DiagnosticId::TensorFormataCompleteTypeArgRequired
        }
        ("SEM011", "tensor_formata_forbids_value_args") => {
            DiagnosticId::TensorFormataForbidsValueArgs
        }
        ("SEM011", "tensor_formata_hole_requires_expected_type") => {
            DiagnosticId::TensorFormataHoleRequiresExpectedType
        }
        ("SEM011", "tensor_formata_unproven_symbolic_reshape") => {
            DiagnosticId::TensorFormataUnprovenSymbolicReshape
        }
        ("SEM011", "tensor_function_not_lifted") => DiagnosticId::TensorFunctionNotLifted,
        ("SEM011", "tensor_index_vector_integer_elements") => {
            DiagnosticId::TensorIndexVectorIntegerElements
        }
        ("SEM011", "tensor_lift_decimal_element_unsupported") => {
            DiagnosticId::TensorLiftDecimalElementUnsupported
        }
        ("SEM011", "tensor_limes_policy_invalid") => DiagnosticId::TensorLimesPolicyInvalid,
        ("SEM011", "tensor_limes_requires_shifted_view") => {
            DiagnosticId::TensorLimesRequiresShiftedView
        }
        ("SEM011", "tensor_math_float_element_required") => {
            DiagnosticId::TensorMathFloatElementRequired
        }
        ("SEM011", "tensor_mean_decimal_rejected") => DiagnosticId::TensorMeanDecimalRejected,
        ("SEM011", "tensor_multiply_requires_glyph") => DiagnosticId::TensorMultiplyRequiresGlyph,
        ("SEM011", "tensor_receiver_creata_type_args") => {
            DiagnosticId::TensorReceiverCreataTypeArgs
        }
        ("SEM011", "tensor_receiver_structa_renamed") => DiagnosticId::TensorReceiverStructaRenamed,
        ("SEM011", "tensor_scalar_index_rank") => DiagnosticId::TensorScalarIndexRank,
        ("SEM011", "tensor_shape_hole_requires_shape_argument") => {
            DiagnosticId::TensorShapeHoleRequiresShapeArgument
        }
        ("SEM011", "tensor_shift_nullable_source_unsupported") => {
            DiagnosticId::TensorShiftNullableSourceUnsupported
        }
        ("SEM011", "tensor_shift_offset_rank_mismatch") => {
            DiagnosticId::TensorShiftOffsetRankMismatch
        }
        ("SEM011", "tensor_slice_view_lowering_unsupported_not_yet") => {
            DiagnosticId::TensorSliceViewLoweringUnsupportedNotYet
        }
        ("SEM011", "tensor_structa_forma_removed") => DiagnosticId::TensorStructaShapeRemoved,
        ("SEM011", "tensor_strue_retired") => DiagnosticId::TensorStrueRetired,
        ("SEM011", "tensor_type_arg_incomplete") => DiagnosticId::TensorTypeArgIncomplete,
        ("SEM011", "textus_index_must_be_numerus_or_range") => {
            DiagnosticId::StringIndexMustBeIntOrRange
        }
        ("SEM011", "textus_literal_too_long") => DiagnosticId::StringLiteralTooLong,
        ("SEM011", "tuple_index_must_be_constant") => DiagnosticId::TupleIndexMustBeConstant,
        ("SEM011", "u64_signed_arithmetic_requires_conversion") => {
            DiagnosticId::U64SignedArithmeticRequiresConversion
        }
        ("SEM011", "unsigned_param_default_not_unsigned") => {
            DiagnosticId::UnsignedParamDefaultNotUnsigned
        }
        ("SEM011", "unsigned_param_negation_refused") => DiagnosticId::UnsignedParamNegationRefused,
        ("SEM011", "unsigned_param_type_arg_not_unsigned") => {
            DiagnosticId::UnsignedParamTypeArgNotUnsigned
        }
        ("SEM011", "unsupported_atomic_method") => DiagnosticId::UnsupportedAtomicMethod,
        ("SEM011", "vacua_requires_collection_type") => DiagnosticId::VacuaRequiresCollectionType,
        ("SEM011", "vacua_requires_resolved_extents") => DiagnosticId::VacuaRequiresResolvedExtents,
        ("SEM011", "variant_constructor_type_args") => DiagnosticId::VariantConstructorTypeArgs,
        ("SEM011", "vector_constructor_forbids_spread") => {
            DiagnosticId::VectorConstructorForbidsSpread
        }
        ("SEM011", "vector_multiply_requires_glyph") => DiagnosticId::VectorMultiplyRequiresGlyph,
        ("SEM011", "window_requires_list") => DiagnosticId::WindowRequiresList,
        ("SEM011", "word_param_default_not_word") => DiagnosticId::WordParamDefaultNotWord,
        ("SEM011", "word_param_type_arg_not_word") => DiagnosticId::WordParamTypeArgNotWord,
        ("SEM011", "words_arithmetic_refused") => DiagnosticId::WordsArithmeticRefused,
        ("SEM011", "words_count_out_of_range") => DiagnosticId::WordsCountOutOfRange,
        ("SEM011", "words_operand_mismatch") => DiagnosticId::WordsOperandMismatch,
        ("SEM011", "words_ordering_refused") => DiagnosticId::WordsOrderingRefused,
        ("SEM011", "words_shift_refused") => DiagnosticId::WordsShiftRefused,
        ("SEM012", "callee_not_callable") => DiagnosticId::SemanticCalleeNotCallable012,
        ("SEM012", "namespace_not_callable") => DiagnosticId::NamespaceNotCallable,
        ("SEM012", "transfer_sink_retired") => DiagnosticId::TransferSinkRetired,
        ("SEM013", "callee_type_args_unsupported") => DiagnosticId::CalleeTypeArgsUnsupported,
        ("SEM013", "expression_type_mismatch") => DiagnosticId::ExpressionTypeMismatchArity,
        ("SEM013", "gpu_builtin_expects_no_arguments") => {
            DiagnosticId::GpuBuiltinExpectsNoArguments
        }
        ("SEM013", "iuncta_construction_arity_mismatch") => {
            DiagnosticId::TupleConstructionArityMismatch
        }
        ("SEM013", "method_accepts_no_arguments") => DiagnosticId::MethodAcceptsNoArguments,
        ("SEM013", "variant_pattern_arity_mismatch") => DiagnosticId::VariantPatternArityMismatch,
        ("SEM013", "vector_constructor_width_arity") => DiagnosticId::VectorConstructorWidthArity,
        ("SEM013", "wrong_number_of_arguments") => DiagnosticId::WrongNumberOfArguments,
        ("SEM013", "wrong_number_of_type_arguments") => DiagnosticId::WrongNumberOfTypeArguments,
        ("SEM014", "bounded_capacity_unsolved") => DiagnosticId::BoundedCapacityUnsolved,
        ("SEM014", "cannot_infer_alternate_exit_type") => {
            DiagnosticId::CannotInferAlternateExitType
        }
        ("SEM014", "cannot_infer_constant_type") => DiagnosticId::CannotInferConstantType,
        ("SEM014", "cannot_infer_empty_list_element_type") => {
            DiagnosticId::CannotInferEmptyListElementType
        }
        ("SEM014", "cannot_infer_expression_type") => DiagnosticId::CannotInferExpressionType,
        ("SEM014", "cannot_infer_field_type") => DiagnosticId::CannotInferFieldType,
        ("SEM014", "cannot_infer_return_type") => DiagnosticId::CannotInferReturnType,
        ("SEM014", "cannot_infer_size_param") => DiagnosticId::CannotInferSizeParam,
        ("SEM014", "cannot_infer_tensor_shape") => DiagnosticId::CannotInferTensorShape,
        ("SEM014", "cannot_infer_union_type") => DiagnosticId::CannotInferUnionType,
        ("SEM014", "cannot_infer_variable_type") => DiagnosticId::CannotInferVariableType,
        ("SEM014", "directional_view_type_not_registered") => {
            DiagnosticId::DirectionalViewTypeNotRegistered
        }
        ("SEM014", "marker_width_unsolved") => DiagnosticId::MarkerWidthUnsolved,
        ("SEM014", "scrinium_type_not_registered") => DiagnosticId::ScriniumTypeNotRegistered,
        ("SEM014", "sermo_type_not_registered") => DiagnosticId::StreamTypeNotRegistered,
        ("SEM014", "vacua_requires_declared_type") => DiagnosticId::VacuaRequiresDeclaredType,
        ("SEM016", "array_ascription_to_map") => DiagnosticId::ArrayAscriptionToMap,
        ("SEM016", "array_ascription_to_tensor") => DiagnosticId::ArrayAscriptionToTensor,
        ("SEM016", "ascii_format_hint_not_capacity") => {
            DiagnosticId::SemanticAsciiFormatHintNotCapacity016
        }
        ("SEM016", "ascii_pack_negative_source") => DiagnosticId::AsciiPackNegativeSource,
        ("SEM016", "ascii_pack_width_overflow") => DiagnosticId::AsciiPackWidthOverflow,
        ("SEM016", "bits_conversion_width_mismatch") => DiagnosticId::BitsConversionWidthMismatch,
        ("SEM016", "bits_via_clause_not_allowed") => DiagnosticId::BitsViaClauseNotAllowed,
        ("SEM016", "bits_via_clause_required") => DiagnosticId::BitsViaClauseRequired,
        ("SEM016", "bivalens_recovery_unsupported") => DiagnosticId::BoolRecoveryUnsupported,
        ("SEM016", "code_hint_pair_mismatch") => DiagnosticId::CodeHintPairMismatch,
        ("SEM016", "complex_endian_hint_required") => DiagnosticId::ComplexEndianHintRequired,
        ("SEM016", "complex_endian_width_unsupported") => {
            DiagnosticId::ComplexEndianWidthUnsupported
        }
        ("SEM016", "complex_via_not_allowed") => DiagnosticId::ComplexViaNotAllowed,
        ("SEM016", "conversio_assign_route_unsupported") => {
            DiagnosticId::ConversionAssignRouteUnsupported
        }
        ("SEM016", "conversio_failure_channel_textus_required") => {
            DiagnosticId::ConversionFailureChannelStringRequired
        }
        ("SEM016", "conversio_failure_channel_value_required") => {
            DiagnosticId::ConversionFailureChannelValueRequired
        }
        ("SEM016", "conversio_map_key_not_textus") => DiagnosticId::ConversionMapKeyNotString,
        ("SEM016", "conversio_via_bits_retired") => DiagnosticId::ConversionViaBitsRetired,
        ("SEM016", "conversio_via_policy_param_mismatch") => {
            DiagnosticId::ConversionViaPolicyParamMismatch
        }
        ("SEM016", "conversio_via_target_takes_no_hint") => {
            DiagnosticId::ConversionViaTargetTakesNoHint
        }
        ("SEM016", "conversio_via_unknown_hint") => DiagnosticId::ConversionViaUnknownHint,
        ("SEM016", "cross_collection_unsupported") => DiagnosticId::CrossCollectionUnsupported,
        ("SEM016", "cursor_to_valor_boundary") => DiagnosticId::CursorToValorBoundary,
        ("SEM016", "decimal_endianness_hint_rejected") => {
            DiagnosticId::DecimalEndiannessHintRejected
        }
        ("SEM016", "decimal_radix_hint_rejected") => DiagnosticId::DecimalRadixHintRejected,
        ("SEM016", "float_to_integer_requires_rounding") => {
            DiagnosticId::FloatToIntegerRequiresRounding
        }
        ("SEM016", "inferred_constructor_ambiguous_union") => {
            DiagnosticId::InferredConstructorAmbiguousUnion
        }
        ("SEM016", "inferred_constructor_entries_need_map") => {
            DiagnosticId::InferredConstructorEntriesNeedMap
        }
        ("SEM016", "inferred_constructor_fields_for_map") => {
            DiagnosticId::InferredConstructorFieldsForMap
        }
        ("SEM016", "inferred_constructor_no_expected_type") => {
            DiagnosticId::InferredConstructorNoExpectedType
        }
        ("SEM016", "intervallum_materialize_lista_element_mismatch") => {
            DiagnosticId::IntervalMaterializeListElementMismatch
        }
        ("SEM016", "intervallum_materialize_tensor_element_mismatch") => {
            DiagnosticId::IntervalMaterializeTensorElementMismatch
        }
        ("SEM016", "json_genus_conversion_requires_json_annotation") => {
            DiagnosticId::JsonClassConversionRequiresJsonAnnotation
        }
        ("SEM016", "list_b32_to_tensor_length_mismatch") => {
            DiagnosticId::ListB32ToTensorLengthMismatch
        }
        ("SEM016", "list_b8_to_tensor_element_unsupported") => {
            DiagnosticId::ListB8ToTensorElementUnsupported
        }
        ("SEM016", "list_b8_to_tensor_length_mismatch") => {
            DiagnosticId::ListB8ToTensorLengthMismatch
        }
        ("SEM016", "list_b8_to_tensor_record_big_endian") => {
            DiagnosticId::ListB8ToTensorRecordBigEndian
        }
        ("SEM016", "list_b8_to_tensor_unspecified") => DiagnosticId::ListB8ToTensorUnspecified,
        ("SEM016", "lista_to_tabula_unsupported") => DiagnosticId::ListToMapUnsupported,
        ("SEM016", "lista_to_tensor_capacity_mismatch") => {
            DiagnosticId::ListToTensorCapacityMismatch
        }
        ("SEM016", "lista_to_tensor_element_mismatch") => DiagnosticId::ListToTensorElementMismatch,
        ("SEM016", "lista_to_tensor_nested") => DiagnosticId::ListToTensorNested,
        ("SEM016", "lista_to_tensor_non_numeric") => DiagnosticId::ListToTensorNotNumeric,
        ("SEM016", "lista_to_textus_unsupported") => DiagnosticId::ListToStringUnsupported,
        ("SEM016", "lista_to_vector_element_mismatch") => DiagnosticId::ListToVectorElementMismatch,
        ("SEM016", "lista_to_vector_literal_required") => DiagnosticId::ListToVectorLiteralRequired,
        ("SEM016", "lista_to_vector_literal_width") => DiagnosticId::ListToVectorLiteralWidth,
        ("SEM016", "matrix_conversion_requires_shaped_arrow") => {
            DiagnosticId::MatrixConversionRequiresShapedArrow
        }
        ("SEM016", "matrix_conversion_shape_mismatch") => {
            DiagnosticId::MatrixConversionShapeMismatch
        }
        ("SEM016", "matrix_materialize_unsupported") => DiagnosticId::MatrixMaterializeUnsupported,
        ("SEM016", "numeric_ascription_requires_conversion") => {
            DiagnosticId::NumericAscriptionRequiresConversion
        }
        ("SEM016", "numeric_to_octeti_unspecified") => DiagnosticId::NumericToBytesUnspecified,
        ("SEM016", "octeti_endian_width_mismatch") => DiagnosticId::BytesEndianWidthMismatch,
        ("SEM016", "octeti_to_bivalens_unsupported") => DiagnosticId::BytesToBoolUnsupported,
        ("SEM016", "octeti_to_fractus_unspecified") => DiagnosticId::BytesToFloatUnspecified,
        ("SEM016", "octeti_to_numerus_unspecified") => DiagnosticId::BytesToIntUnspecified,
        ("SEM016", "octeti_to_vector_unspecified") => DiagnosticId::BytesToVectorUnspecified,
        ("SEM016", "ordo_conversio_recovery_unsupported") => {
            DiagnosticId::EnumConversionRecoveryUnsupported
        }
        ("SEM016", "ordo_conversio_string_member") => DiagnosticId::EnumConversionStringMember,
        ("SEM016", "promissum_source_boundary") => DiagnosticId::PromiseSourceBoundary,
        ("SEM016", "promissum_target_boundary") => DiagnosticId::PromiseTargetBoundary,
        ("SEM016", "promissum_to_valor_boundary") => DiagnosticId::PromiseToValorBoundary,
        ("SEM016", "record_conversion_requires_reconstruction") => {
            DiagnosticId::RecordConversionRequiresReconstruction
        }
        ("SEM016", "rectangular_lista_literal_leaf") => DiagnosticId::RectangularListLiteralLeaf,
        ("SEM016", "rectangular_lista_literal_ragged") => {
            DiagnosticId::RectangularListLiteralRagged
        }
        ("SEM016", "rectangular_lista_literal_row_length") => {
            DiagnosticId::RectangularListLiteralRowLength
        }
        ("SEM016", "rectangular_lista_literal_shape") => DiagnosticId::RectangularListLiteralShape,
        ("SEM016", "rectangular_lista_literal_spread") => {
            DiagnosticId::RectangularListLiteralSpread
        }
        ("SEM016", "rectangular_lista_literal_target") => {
            DiagnosticId::RectangularListLiteralTarget
        }
        ("SEM016", "regex_operand_unsupported") => DiagnosticId::RegexOperandUnsupported,
        ("SEM016", "regex_recovery_unsupported") => DiagnosticId::RegexRecoveryUnsupported,
        ("SEM016", "register_bridge_element_unsupported") => {
            DiagnosticId::RegisterBridgeElementUnsupported
        }
        ("SEM016", "register_bridge_width_mismatch") => DiagnosticId::RegisterBridgeWidthMismatch,
        ("SEM016", "register_out_element_mismatch") => DiagnosticId::RegisterOutElementMismatch,
        ("SEM016", "register_window_width_mismatch") => DiagnosticId::RegisterWindowWidthMismatch,
        ("SEM016", "scalar_to_tensor_unsupported") => DiagnosticId::ScalarToTensorUnsupported,
        ("SEM016", "sermo_materialize_target_unsupported") => {
            DiagnosticId::StreamMaterializeTargetUnsupported
        }
        ("SEM016", "shaped_conversion_execution_unsupported") => {
            DiagnosticId::ShapedConversionExecutionUnsupported
        }
        ("SEM016", "size_lift_negative") => DiagnosticId::SizeLiftNegative,
        ("SEM016", "sparsa_collection_unsupported") => DiagnosticId::SparsaCollectionUnsupported,
        ("SEM016", "sparsa_tensor_element_mismatch") => DiagnosticId::SparsaTensorElementMismatch,
        ("SEM016", "sparsa_tensor_shape_mismatch") => DiagnosticId::SparsaTensorShapeMismatch,
        ("SEM016", "tensor_element_mismatch") => DiagnosticId::TensorElementMismatch,
        ("SEM016", "tensor_shape_mismatch") => DiagnosticId::TensorShapeMismatch,
        ("SEM016", "tensor_to_list_b8_element_unsupported") => {
            DiagnosticId::TensorToListB8ElementUnsupported
        }
        ("SEM016", "tensor_to_list_b8_unspecified") => DiagnosticId::TensorToListB8Unspecified,
        ("SEM016", "tensor_to_scalar_unsupported") => DiagnosticId::TensorToScalarUnsupported,
        ("SEM016", "textus_to_lista_unsupported") => DiagnosticId::StringToListUnsupported,
        ("SEM016", "unsupported_conversio") => DiagnosticId::UnsupportedConversion,
        ("SEM016", "valor_to_cursor_boundary") => DiagnosticId::ValorToCursorBoundary,
        ("SEM016", "valor_to_promissum_boundary") => DiagnosticId::ValorToPromiseBoundary,
        ("SEM016", "valor_to_regex_unsupported") => DiagnosticId::ValorToRegexUnsupported,
        ("SEM016", "valor_to_sized_numeric_unsupported") => {
            DiagnosticId::ValorToSizedNumericUnsupported
        }
        ("SEM016", "valor_verte_unsupported") => DiagnosticId::ValorVerteUnsupported,
        ("SEM016", "vector_to_octeti_unspecified") => DiagnosticId::VectorToBytesUnspecified,
        ("SEM016", "word_conversio_recovery_unsupported") => {
            DiagnosticId::WordConversionRecoveryUnsupported
        }
        ("SEM017", "import_target_bound") => DiagnosticId::ImportTargetBound,
        ("SEM017", "nondum_function_for_target") => DiagnosticId::NondumFunctionForTarget,
        ("SEM017", "nondum_method_for_target") => DiagnosticId::NondumMethodForTarget,
        ("SEM018", "annotatio_duplicate_field") => DiagnosticId::AnnotatioDuplicateField,
        ("SEM018", "annotatio_duplicate_marker") => DiagnosticId::AnnotatioDuplicateMarker,
        ("SEM018", "annotatio_invalid_attachment") => DiagnosticId::AnnotatioInvalidAttachment,
        ("SEM018", "annotatio_invalid_field_type") => DiagnosticId::AnnotatioInvalidFieldType,
        ("SEM018", "annotatio_invalid_marker") => DiagnosticId::AnnotatioInvalidMarker,
        ("SEM018", "annotatio_invalid_payload") => DiagnosticId::AnnotatioInvalidPayload,
        ("SEM018", "annotatio_method_unsupported") => DiagnosticId::AnnotatioMethodUnsupported,
        ("SEM018", "annotatio_misplaced") => DiagnosticId::AnnotatioMisplaced,
        ("SEM018", "annotatio_missing_field") => DiagnosticId::AnnotatioMissingField,
        ("SEM018", "annotatio_not_a_contract") => DiagnosticId::AnnotatioNotAContract,
        ("SEM018", "annotatio_unknown_contract") => DiagnosticId::AnnotatioUnknownContract,
        ("SEM018", "annotatio_unknown_field") => DiagnosticId::AnnotatioUnknownField,
        ("SEM018", "annotatio_unknown_target") => DiagnosticId::SemanticAnnotatioUnknownTarget,
        ("SEM018", "answer_handler_arity") => DiagnosticId::AnswerHandlerArity,
        ("SEM018", "answer_handler_bodyless") => DiagnosticId::AnswerHandlerBodyless,
        ("SEM018", "answer_handler_externa") => DiagnosticId::AnswerHandlerExtern,
        ("SEM018", "answer_handler_generic") => DiagnosticId::AnswerHandlerGeneric,
        ("SEM018", "answer_handler_kernel") => DiagnosticId::AnswerHandlerKernel,
        ("SEM018", "answer_handler_multiple_routes") => DiagnosticId::AnswerHandlerMultipleRoutes,
        ("SEM018", "answer_handler_not_top_level_functio") => {
            DiagnosticId::AnswerHandlerNotTopLevelFunction
        }
        ("SEM018", "answer_route_reserved") => DiagnosticId::AnswerRouteReserved,
        ("SEM018", "answer_route_shape") => DiagnosticId::AnswerRouteShape,
        ("SEM018", "commune_on_non_union") => DiagnosticId::CommuneOnNotUnion,
        ("SEM018", "conflicting_backward") => DiagnosticId::ConflictingBackward,
        ("SEM018", "conflicting_backward_without_air") => {
            DiagnosticId::ConflictingBackwardWithoutAir
        }
        ("SEM018", "conflicting_lane") => DiagnosticId::ConflictingLane,
        ("SEM018", "contract_annotation_invalid") => DiagnosticId::ContractAnnotationInvalid,
        ("SEM018", "empty_radix_typus_domain") => DiagnosticId::SemanticEmptyRadixTypeDomain,
        ("SEM018", "evm_contract_unsupported") => DiagnosticId::EvmContractUnsupported,
        ("SEM018", "evm_contract_unsupported_not_yet") => {
            DiagnosticId::EvmContractUnsupportedNotYet
        }
        ("SEM018", "extra_backward_args") => DiagnosticId::ExtraBackwardArgs,
        ("SEM018", "json_annotation_unsupported_site") => {
            DiagnosticId::JsonAnnotationUnsupportedSite
        }
        ("SEM018", "json_field_annotation_option") => DiagnosticId::JsonFieldAnnotationOption,
        ("SEM018", "json_field_annotation_outside_json_genus") => {
            DiagnosticId::JsonFieldAnnotationOutsideJsonClass
        }
        ("SEM018", "json_field_nomen_empty") => DiagnosticId::JsonFieldNomenEmpty,
        ("SEM018", "json_genus_duplicate_field_name") => DiagnosticId::JsonClassDuplicateFieldName,
        ("SEM018", "json_genus_field_type_unsupported") => {
            DiagnosticId::JsonClassFieldTypeUnsupported
        }
        ("SEM018", "json_genus_map_key_not_textus") => DiagnosticId::JsonClassMapKeyNotString,
        ("SEM018", "json_genus_nested_requires_json") => DiagnosticId::JsonClassNestedRequiresJson,
        ("SEM018", "missing_backward_name") => DiagnosticId::MissingBackwardName,
        ("SEM018", "missing_directive") => DiagnosticId::MissingDirective,
        ("SEM018", "missing_lane_value") => DiagnosticId::MissingLaneValue,
        ("SEM018", "missing_type_param") => DiagnosticId::MissingTypeParam,
        ("SEM018", "non_identifier_type_param") => DiagnosticId::NotIdentifierTypeParam,
        ("SEM018", "non_string_backward_name") => DiagnosticId::NotStringBackwardName,
        ("SEM018", "non_string_lane_value") => DiagnosticId::NotStringLaneValue,
        ("SEM018", "non_type_allowed") => DiagnosticId::NotTypeAllowed,
        ("SEM018", "protecta_reserved") => DiagnosticId::ProtectedReserved,
        ("SEM018", "radix_contract_closing_shape") => DiagnosticId::RadixContractClosingShape,
        ("SEM018", "radix_contract_duplicate") => DiagnosticId::RadixContractDuplicate,
        ("SEM018", "radix_contract_ordering_shape") => DiagnosticId::RadixContractOrderingShape,
        ("SEM018", "radix_contract_placement") => DiagnosticId::RadixContractPlacement,
        ("SEM018", "radix_contract_role_missing") => DiagnosticId::RadixContractRoleMissing,
        ("SEM018", "radix_contract_sinking_shape") => DiagnosticId::RadixContractSinkingShape,
        ("SEM018", "radix_contract_unknown_role") => DiagnosticId::RadixContractUnknownRole,
        ("SEM018", "union_conversio_misplaced") => DiagnosticId::UnionConversionMisplaced,
        ("SEM018", "unknown_directive") => DiagnosticId::UnknownDirective,
        ("SEM018", "unknown_lane") => DiagnosticId::UnknownLane,
        ("SEM018", "unsupported_placement") => DiagnosticId::UnsupportedPlacement,
        ("SEM019", "conflicting_visibility") => DiagnosticId::ConflictingVisibility,
        ("SEM020", "assignment_to_commune_field") => DiagnosticId::AssignmentToCommuneField,
        ("SEM020", "assignment_to_const_member") => DiagnosticId::AssignmentToConstMember,
        ("SEM020", "assignment_to_constant") => DiagnosticId::AssignmentToConstant,
        ("SEM020", "assignment_to_fixum_field") => DiagnosticId::AssignmentToConstField,
        ("SEM020", "copy_into_target_immutable") => DiagnosticId::CopyIntoTargetImmutable,
        ("SEM020", "immutable_second_assignment") => DiagnosticId::ImmutableSecondAssignment,
        ("SEM020", "imperativus_operator_method_requires_varia_receiver") => {
            DiagnosticId::ImperativusOperatorMethodRequiresMutReceiver
        }
        ("SEM020", "mut_argument_not_writable") => DiagnosticId::MutArgumentNotWritable,
        ("SEM020", "mut_payload_binding_requires_writable_subject") => {
            DiagnosticId::MutPayloadBindingRequiresWritableSubject
        }
        ("SEM020", "mutating_receiver_through_const") => DiagnosticId::MutatingReceiverThroughConst,
        ("SEM020", "union_member_not_varia") => DiagnosticId::UnionMemberNotMut,
        ("SEM021", "invalid_assignment_target") => DiagnosticId::InvalidAssignmentTarget,
        ("SEM030", "break_outside_breakable") => DiagnosticId::BreakOutsideBreakable,
        ("SEM031", "continue_outside_loop") => DiagnosticId::ContinueOutsideLoop,
        ("SEM032", "return_outside_function") => DiagnosticId::ReturnOutsideFunction,
        ("SEM033", "control_flow_fallthrough") => DiagnosticId::ControlFlowFallthrough,
        ("SEM033", "redde_requires_return_type") => DiagnosticId::ReturnRequiresReturnType,
        ("SEM033", "reducta_carry_fallthrough") => DiagnosticId::ReductionCarryFallthrough,
        ("SEM040", "missing_cases") => DiagnosticId::MissingCases,
        ("SEM040", "missing_union_members") => DiagnosticId::MissingUnionMembers,
        ("SEM040", "missing_variants") => DiagnosticId::MissingVariants,
        ("SEM041", "after_catchall") => DiagnosticId::AfterCatchall,
        ("SEM042", "duplicate_literal") => DiagnosticId::DuplicateLiteral,
        ("SEM042", "duplicate_type_pattern") => DiagnosticId::DuplicateTypePattern,
        ("SEM042", "duplicate_variant") => DiagnosticId::DuplicateVariant,
        ("SEM043", "enum_scrutinee") => DiagnosticId::EnumScrutinee,
        ("SEM043", "single_enum_scrutinee") => DiagnosticId::SingleEnumScrutinee,
        ("SEM044", "catchall_arm") => DiagnosticId::CatchallArm,
        ("SEM050", "moved_in_loop") => DiagnosticId::MovedInLoop,
        ("SEM050", "moved_name_captured_by_closure") => DiagnosticId::MovedNameCapturedByClosure,
        ("SEM050", "use_after_move") => DiagnosticId::SemanticUseAfterMove050,
        ("SEM050", "use_after_own") => DiagnosticId::UseAfterOwn,
        ("SEM051", "borrow_of_moved") => DiagnosticId::SemanticBorrowOfMoved051,
        ("SEM052", "mutable_borrow_conflict") => DiagnosticId::MutableBorrowConflict,
        ("SEM052", "shared_borrow_conflict") => DiagnosticId::SharedBorrowConflict,
        ("SEM052", "use_while_mutably_borrowed") => DiagnosticId::UseWhileMutablyBorrowed,
        ("SEM052", "write_while_borrowed") => DiagnosticId::WriteWhileBorrowed,
        ("SEM053", "cannot_move_while_borrowed") => DiagnosticId::CannotMoveWhileBorrowed,
        ("SEM054", "ref_view_escape_closure") => DiagnosticId::RefViewEscapeClosure,
        ("SEM054", "ref_view_escape_return") => DiagnosticId::RefViewEscapeReturn,
        ("SEM055", "shadowed_variable") => DiagnosticId::ShadowedVariable,
        ("SEM056", "assign_through_ref") => DiagnosticId::AssignThroughRef,
        ("SEM056", "assign_to_de_parameter") => DiagnosticId::AssignToFromParameter,
        ("SEM056", "assign_to_nonmut_tensor_param") => DiagnosticId::AssignToNonmutTensorParam,
        ("SEM056", "mutating_receiver_through_ref") => DiagnosticId::MutatingReceiverThroughRef,
        ("SEM057", "axis_marker_required") => DiagnosticId::AxisMarkerRequired,
        ("SEM057", "axis_marker_unexpected") => DiagnosticId::AxisMarkerUnexpected,
        ("SEM057", "call_marker_mismatch") => DiagnosticId::CallMarkerMismatch,
        ("SEM057", "call_marker_missing") => DiagnosticId::CallMarkerMissing,
        ("SEM057", "call_marker_on_read_only") => DiagnosticId::CallMarkerOnReadOnly,
        ("SEM057", "copy_into_alias") => DiagnosticId::CopyIntoAlias,
        ("SEM057", "copy_into_target_not_storage") => DiagnosticId::CopyIntoTargetNotStorage,
        ("SEM057", "copy_into_target_view") => DiagnosticId::CopyIntoTargetView,
        ("SEM057", "de_to_in_or_ex_position") => DiagnosticId::FromToInOrOwnPosition,
        ("SEM057", "deref_into_own") => DiagnosticId::DerefIntoOwn,
        ("SEM057", "field_into_own") => DiagnosticId::FieldIntoOwn,
        ("SEM057", "index_into_own") => DiagnosticId::IndexIntoOwn,
        ("SEM057", "kernel_argument_overlap") => DiagnosticId::KernelArgumentOverlap,
        ("SEM057", "mut_into_own") => DiagnosticId::MutIntoOwn,
        ("SEM057", "mut_tensor_param_rebind") => DiagnosticId::MutTensorParamRebind,
        ("SEM057", "own_argument_loop_binder") => DiagnosticId::OwnArgumentLoopBinder,
        ("SEM057", "own_argument_module_constant") => DiagnosticId::OwnArgumentModuleConstant,
        ("SEM057", "own_argument_not_local_binding") => DiagnosticId::OwnArgumentNotLocalBinding,
        ("SEM057", "own_argument_unmarked_parameter") => DiagnosticId::OwnArgumentUnmarkedParameter,
        ("SEM057", "projection_into_own") => DiagnosticId::ProjectionIntoOwn,
        ("SEM057", "ref_into_own") => DiagnosticId::RefIntoOwn,
        ("SEM057", "ref_to_mut_or_own_position") => DiagnosticId::RefToMutOrOwnPosition,
        ("SEM057", "shared_into_own") => DiagnosticId::SharedIntoOwn,
        ("SEM057", "size_marker_required") => DiagnosticId::SizeMarkerRequired,
        ("SEM057", "size_marker_unexpected") => DiagnosticId::SizeMarkerUnexpected,
        ("SEM057", "tensor_view_escape") => DiagnosticId::TensorViewEscape,
        ("SEM057", "tensor_view_read_only") => DiagnosticId::TensorViewReadOnly,
        ("SEM057", "unmarked_into_own") => DiagnosticId::UnmarkedIntoOwn,
        ("SEM057", "via_marker_required") => DiagnosticId::ViaMarkerRequired,
        ("SEM057", "via_marker_unexpected") => DiagnosticId::ViaMarkerUnexpected,
        ("SEM058", "possibly_uninitialized") => DiagnosticId::PossiblyUninitialized,
        ("SEM060", "constant_arithmetic_overflow") => DiagnosticId::ConstantArithmeticOverflow,
        ("SEM060", "constant_deferred") => DiagnosticId::ConstantDeferred,
        ("SEM060", "constant_dependency") => DiagnosticId::ConstantDependency,
        ("SEM060", "constant_division_by_zero") => DiagnosticId::ConstantDivisionByZero,
        ("SEM060", "constant_initializer_not_constant") => {
            DiagnosticId::ConstantInitializerNotConstant
        }
        ("SEM061", "insere_file_missing") => DiagnosticId::EmbedFileMissing,
        ("SEM061", "insere_file_unreadable") => DiagnosticId::EmbedFileUnreadable,
        ("SEM061", "insere_invalid_utf8") => DiagnosticId::EmbedInvalidUtf8,
        ("SEM061", "insere_no_source_root") => DiagnosticId::EmbedNoSourceRoot,
        ("SEM061", "insere_outside_constant") => DiagnosticId::EmbedOutsideConstant,
        ("SEM061", "insere_path_absolute") => DiagnosticId::EmbedPathAbsolute,
        ("SEM061", "insere_path_escapes_package") => DiagnosticId::EmbedPathEscapesPackage,
        ("SEM061", "insere_type_invalid") => DiagnosticId::EmbedTypeInvalid,
        ("SEM061", "insere_type_required") => DiagnosticId::EmbedTypeRequired,
        ("SEM062", "top_level_binding") => DiagnosticId::TopLevelBinding,
        ("SEM063", "member_interna_call") => DiagnosticId::MemberInternalCall,
        ("SEM063", "member_interna_construct") => DiagnosticId::MemberInternalConstruct,
        ("SEM063", "member_interna_read") => DiagnosticId::MemberInternalRead,
        ("SEM063", "member_interna_write") => DiagnosticId::MemberInternalWrite,
        ("SEM063", "member_private_call") => DiagnosticId::MemberPrivateCall,
        ("SEM063", "member_private_construct") => DiagnosticId::MemberPrivateConstruct,
        ("SEM063", "member_private_read") => DiagnosticId::MemberPrivateRead,
        ("SEM063", "member_private_write") => DiagnosticId::MemberPrivateWrite,
        ("SEM063", "union_member_visibility_differs") => DiagnosticId::UnionMemberVisibilityDiffers,
        ("SEM064", "praefixum_captures_local") => DiagnosticId::ComptimeCapturesLocal,
        ("SEM064", "praefixum_failed") => DiagnosticId::ComptimeFailed,
        ("SEM064", "praefixum_forbidden") => DiagnosticId::ComptimeForbidden,
        ("SEM064", "praefixum_import_unavailable") => DiagnosticId::ComptimeImportUnavailable,
        ("SEM064", "praefixum_no_result") => DiagnosticId::ComptimeNoResult,
        ("SEM064", "praefixum_outside_constant") => DiagnosticId::ComptimeOutsideConstant,
        ("SEM064", "praefixum_result_not_literal") => DiagnosticId::ComptimeResultNotLiteral,
        ("SEM064", "praefixum_step_limit") => DiagnosticId::ComptimeStepLimit,
        ("SEM064", "praefixum_type_parameter") => DiagnosticId::ComptimeTypeParameter,
        ("SEM064", "praefixum_unsupported") => DiagnosticId::ComptimeUnsupported,
        ("SEM065", "const_shared_into_var") => DiagnosticId::ConstSharedIntoVar,
        ("SEM066", "copy_nonduplicable_member") => DiagnosticId::CopyNonduplicableMember,
        ("SEM067", "bounded_buffer_capture") => DiagnosticId::BoundedBufferCapture,
        ("SEM067", "bounded_buffer_named_place") => DiagnosticId::BoundedBufferNamedPlace,
        ("SEM067", "explicit_value_needs_marker") => DiagnosticId::ExplicitValueNeedsMarker,
        ("WARN001", "unused_binding") => DiagnosticId::UnusedBinding,
        ("WARN001", "unused_variable") => DiagnosticId::WarnUnusedVariable001,
        ("WARN002", "unused_import") => DiagnosticId::WarnUnusedImport002,
        ("WARN003", "unused_function") => DiagnosticId::WarnUnusedFunction003,
        ("WARN004", "unreachable_code") => DiagnosticId::WarnUnreachableCode004,
        ("WARN005", "unnecessary_cast") => DiagnosticId::WarnUnnecessaryCast005,
        ("WARN008", "unused_mut_parameter") => DiagnosticId::UnusedMutParameter,
        ("WARN009", "unused_own_parameter") => DiagnosticId::UnusedOwnParameter,
        ("WARN010", "explicit_ignotum_annotation") => {
            DiagnosticId::WarnExplicitUnknownAnnotation010
        }
        ("WARN011", "wildcard_absorbs_null") => DiagnosticId::WildcardAbsorbsNull,
        ("WARN013", "unnecessary_varia") => DiagnosticId::WarnUnnecessaryMut013,
        ("WARN014", "file_interface_export_skipped") => DiagnosticId::FileInterfaceExportSkipped,
        ("WARN016", "monomorphic_hole_solved_to_union") => {
            DiagnosticId::WarnMonomorphicHoleSolvedToUnion016
        }
        ("WARN017", "union_hole_solved_monomorphically") => {
            DiagnosticId::WarnUnionHoleSolvedMonomorphically017
        }
        ("WARN018", "prefer_string_template") => DiagnosticId::WarnPreferStringTemplate018,
        ("WARN019", "mut_local") => DiagnosticId::MutLocal,
        ("WARN021", "builtin_word_shadowed") => DiagnosticId::BuiltinWordShadowed,
        ("WARN021", "empty_marker_shadowing") => DiagnosticId::WarnEmptyMarkerShadowing021,
        ("WARN021", "value_literal_shadowing") => DiagnosticId::ValueLiteralShadowing,
        ("WARN022", "unbounded_textus_index") => DiagnosticId::UnboundedStringIndex,
        ("WARN023", "type_test_member_absent") => DiagnosticId::WarnTypeTestMemberAbsent023,
        ("WARN025", "union_no_common_members") => DiagnosticId::WarnUnionNoCommonMembers025,
        ("WARN026", "union_method_signature_shadowed") => {
            DiagnosticId::WarnUnionMethodSignatureShadowed026
        }
        ("WARN027", "complexity_budget_exceeded") => DiagnosticId::ComplexityBudgetExceeded,
        ("WARN028", "redundant_member_publica") => DiagnosticId::RedundantMemberPublic,
        ("WARN029", "coverage_unchecked") => DiagnosticId::CoverageUnchecked,
        ("WARN030", "leading_underscore") => DiagnosticId::LeadingUnderscore,
        ("WARN031", "closable_in_cycle") => DiagnosticId::ClosableInCycle,
        ("WARN032", "positional_lane_param") => DiagnosticId::WarnPositionalLaneParam032,
        ("WARN033", "unproven_kernel_index") => DiagnosticId::UnprovenKernelIndex,
        ("WARN034", "prefer_guillemet_for_quote") => DiagnosticId::PreferGuillemetForQuote,
        ("WARN035", "mixed_plain_numbered_template_holes") => {
            DiagnosticId::MixedPlainNumberedTemplateHoles
        }
        ("WARN036", "trap_error_channel_empty") => DiagnosticId::WarnTrapErrorChannelEmpty036,
        ("WARN037", "import_binding_retired") => DiagnosticId::ImportBindingRetired,
        ("WARN038", "batch_host_sync") => DiagnosticId::WarnBatchHostSync038,
        ("WARN039", "narrowing_annotation_guard") => DiagnosticId::NarrowingAnnotationGuard,
        ("WARN040", "nucleum_untyped_int_literal") => DiagnosticId::KernelUntypedIntLiteral,
        ("WARN041", "io_form_deprecated") => DiagnosticId::IoFormDeprecated,
        ("WARN042", "redundant_value_equality") => DiagnosticId::RedundantValueEquality,
        #[cfg(test)]
        ("SEM010", "test" | "recursive") => DiagnosticId::TypeMismatch,
        _ => {
            debug_assert!(
                false,
                "unregistered typecheck diagnostic pair: ({code}, {issue:?})"
            );
            DiagnosticId::TypeMismatch
        }
    }
}
