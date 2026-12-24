//! Canonical dynamic value carrier for Faber `valor` and `ignotum`.

use crate::{Ascii, Instans, InstansPraecisio, Magnus};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{BuildHasher, Hash};
use std::ops::{Deref, DerefMut};

/// A `tabula` carrier: the field map plus the display order to use for it.
///
/// The map stays a `BTreeMap`, so lookup, extraction and iteration keep their
/// key-sorted semantics. `order` records the names a display walks first: a
/// boxed genus records its declaration order, while an ordinary map carries
/// its sorted key order, which is the previous display.
#[derive(Clone, Default)]
pub struct Tabula {
    fields: BTreeMap<String, Valor>,
    order: Vec<String>,
    genus: Option<String>,
}

impl Tabula {
    /// A map whose display order is its sorted key order.
    #[must_use]
    pub fn new(fields: BTreeMap<String, Valor>) -> Self {
        let order = fields.keys().cloned().collect();
        Self {
            fields,
            order,
            genus: None,
        }
    }

    /// A map whose display order is `order`, with any unlisted field appended
    /// in sorted key order (the runner's `ordered_field_rows` shape).
    #[must_use]
    pub fn ordered(fields: BTreeMap<String, Valor>, order: Vec<String>) -> Self {
        Self {
            fields,
            order,
            genus: None,
        }
    }

    /// A boxed genus whose display order is `order` and whose nominal tag is `genus`.
    #[must_use]
    pub fn genus(
        fields: BTreeMap<String, Valor>,
        order: Vec<String>,
        genus: impl Into<String>,
    ) -> Self {
        Self {
            fields,
            order,
            genus: Some(genus.into()),
        }
    }

    /// The nominal genus name when this `Tabula` came from boxing a `genus`.
    #[must_use]
    pub fn genus_name(&self) -> Option<&str> {
        self.genus.as_deref()
    }

    /// The field map, in key order.
    #[must_use]
    pub fn fields(&self) -> &BTreeMap<String, Valor> {
        &self.fields
    }

    /// The recorded display order.
    #[must_use]
    pub fn order(&self) -> &[String] {
        &self.order
    }

    /// Fields in display order, with any unrecorded field appended in key order.
    pub fn ordered_iter(&self) -> impl Iterator<Item = (&String, &Valor)> {
        let recorded: HashSet<&str> = self.order.iter().map(String::as_str).collect();
        self.order
            .iter()
            .filter_map(|name| self.fields.get_key_value(name))
            .chain(
                self.fields
                    .iter()
                    .filter(move |(name, _)| !recorded.contains(name.as_str())),
            )
    }
}

impl std::fmt::Debug for Tabula {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.fields.fmt(f)
    }
}

impl PartialEq for Tabula {
    fn eq(&self, other: &Self) -> bool {
        self.fields == other.fields
    }
}

impl Deref for Tabula {
    type Target = BTreeMap<String, Valor>;

    fn deref(&self) -> &Self::Target {
        &self.fields
    }
}

impl DerefMut for Tabula {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.fields
    }
}

impl From<BTreeMap<String, Valor>> for Tabula {
    fn from(fields: BTreeMap<String, Valor>) -> Self {
        Self::new(fields)
    }
}

/// Canonical dynamic value for Faber `valor` / `ignotum` lowering.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum Valor {
    #[default]
    Nihil,
    Bivalens(bool),
    Numerus(i64),
    /// An integer beyond `i64` (the unbounded `inf` width). Canonical: a value that fits
    /// `i64` is always [`Valor::Numerus`]; build this through `Valor::from(Magnus)`.
    Magnus(Magnus),
    Fractus(f64),
    Textus(String),
    Octeti(Vec<u8>),
    Lista(Vec<Valor>),
    /// Flattened dense tensor carried by `valor`: prints like a list, but is neither `lista` nor a live `tensor` handle.
    Tensor(Vec<Valor>),
    Tabula(Tabula),
    /// RFC3339 datetime wire form — not HAL `tempus`; typed extraction is `instans`.
    Instans(String),
}

impl Valor {
    #[must_use]
    pub fn is_nihil(&self) -> bool {
        matches!(self, Valor::Nihil)
    }

    #[must_use]
    pub fn tensor_from_list<T: Into<Valor>>(items: Vec<T>) -> Self {
        Self::Tensor(items.into_iter().map(Into::into).collect())
    }
}

/// Runtime extraction trait for `valor ↦ T` lowering.
///
/// WHY: aggregate and genus walks need a shared per-type hook codegen can call
/// without inlining arbitrary-depth `match` trees. Scalar impls live here;
/// `valor ↦ instans` remains on `Instans::try_from_valor`.
///
/// Collection impls are **atomic**: one failed element makes the whole extraction
/// return `None`.
pub trait FromValor: Sized {
    fn from_valor(v: &Valor) -> Option<Self>;
}

impl FromValor for () {
    fn from_valor(v: &Valor) -> Option<Self> {
        match v {
            Valor::Nihil => Some(()),
            _ => None,
        }
    }
}

impl FromValor for bool {
    fn from_valor(v: &Valor) -> Option<Self> {
        match v {
            Valor::Bivalens(b) => Some(*b),
            _ => None,
        }
    }
}

impl FromValor for i64 {
    fn from_valor(v: &Valor) -> Option<Self> {
        match v {
            Valor::Numerus(n) => Some(*n),
            _ => None,
        }
    }
}

impl FromValor for Magnus {
    fn from_valor(v: &Valor) -> Option<Self> {
        match v {
            Valor::Numerus(n) => Some(Magnus::from_i64(*n)),
            Valor::Magnus(m) => Some(m.clone()),
            _ => None,
        }
    }
}

impl FromValor for u8 {
    fn from_valor(v: &Valor) -> Option<Self> {
        match v {
            Valor::Numerus(n) => u8::try_from(*n).ok(),
            _ => None,
        }
    }
}

impl FromValor for f64 {
    fn from_valor(v: &Valor) -> Option<Self> {
        match v {
            Valor::Fractus(f) => Some(*f),
            // SAFETY: intentional f64 conversion from integer; precision loss acceptable.
            #[allow(clippy::cast_precision_loss)]
            Valor::Numerus(n) => Some(*n as f64),
            _ => None,
        }
    }
}

impl FromValor for String {
    fn from_valor(v: &Valor) -> Option<Self> {
        match v {
            Valor::Textus(s) | Valor::Instans(s) => Some(s.clone()),
            _ => None,
        }
    }
}

impl FromValor for Ascii {
    fn from_valor(v: &Valor) -> Option<Self> {
        let text = String::from_valor(v)?;
        Ascii::try_from_textus(&text)
    }
}

impl FromValor for Valor {
    fn from_valor(v: &Valor) -> Option<Self> {
        Some(v.clone())
    }
}

impl FromValor for Instans {
    fn from_valor(v: &Valor) -> Option<Self> {
        Instans::try_from_valor(v, InstansPraecisio::Secunda)
    }
}

impl<T> FromValor for Vec<T>
where
    T: FromValor,
{
    fn from_valor(v: &Valor) -> Option<Self> {
        let (Valor::Lista(items) | Valor::Tensor(items)) = v else {
            return None;
        };
        items.iter().map(T::from_valor).collect()
    }
}

impl<T, S> FromValor for HashSet<T, S>
where
    T: FromValor + Eq + Hash,
    S: BuildHasher + Default,
{
    fn from_valor(v: &Valor) -> Option<Self> {
        let (Valor::Lista(items) | Valor::Tensor(items)) = v else {
            return None;
        };
        items.iter().map(T::from_valor).collect()
    }
}

impl<V, S> FromValor for HashMap<String, V, S>
where
    V: FromValor,
    S: BuildHasher + Default,
{
    fn from_valor(v: &Valor) -> Option<Self> {
        let Valor::Tabula(tab) = v else {
            return None;
        };
        tab.iter()
            .map(|(key, value)| Some((key.clone(), V::from_valor(value)?)))
            .collect()
    }
}

/// Shared mutable carriers decode like their contents: emitted maps may be `Rc<RefCell<_>>`.
impl<T: FromValor> FromValor for std::rc::Rc<std::cell::RefCell<T>> {
    fn from_valor(v: &Valor) -> Option<Self> {
        T::from_valor(v).map(|inner| Self::new(std::cell::RefCell::new(inner)))
    }
}

impl<T: Clone> From<std::rc::Rc<std::cell::RefCell<T>>> for Valor
where
    Valor: From<T>,
{
    fn from(value: std::rc::Rc<std::cell::RefCell<T>>) -> Self {
        Valor::from(value.borrow().clone())
    }
}

impl From<()> for Valor {
    fn from((): ()) -> Self {
        Valor::Nihil
    }
}

impl From<bool> for Valor {
    fn from(value: bool) -> Self {
        Valor::Bivalens(value)
    }
}

impl From<i64> for Valor {
    fn from(value: i64) -> Self {
        Valor::Numerus(value)
    }
}

// Collection conversion uses `Into<Valor>` for every element. Widen the
// narrow integer carriers without changing their value.
macro_rules! narrow_integer_valor {
    ($($ty:ty),* $(,)?) => {
        $(impl From<$ty> for Valor {
            fn from(value: $ty) -> Self {
                Valor::Numerus(i64::from(value))
            }
        })*
    };
}
narrow_integer_valor!(i8, i16, i32, u8, u16, u32);

impl From<u64> for Valor {
    fn from(value: u64) -> Self {
        Valor::from(Magnus::from_u64(value))
    }
}

impl From<i128> for Valor {
    fn from(value: i128) -> Self {
        Valor::from(Magnus::from(value))
    }
}

impl From<u128> for Valor {
    fn from(value: u128) -> Self {
        Valor::from(Magnus::from(value))
    }
}

impl From<Magnus> for Valor {
    fn from(value: Magnus) -> Self {
        value
            .to_i64()
            .map_or_else(|| Valor::Magnus(value), Valor::Numerus)
    }
}

impl From<f64> for Valor {
    fn from(value: f64) -> Self {
        Valor::Fractus(value)
    }
}

impl From<f32> for Valor {
    fn from(value: f32) -> Self {
        Valor::Fractus(f64::from(value))
    }
}

impl From<String> for Valor {
    fn from(value: String) -> Self {
        Valor::Textus(value)
    }
}

impl From<&str> for Valor {
    fn from(value: &str) -> Self {
        Valor::Textus(value.to_owned())
    }
}

impl From<Ascii> for Valor {
    fn from(value: Ascii) -> Self {
        Valor::Textus(value.to_textus())
    }
}

impl From<Option<Valor>> for Valor {
    fn from(value: Option<Valor>) -> Self {
        value.unwrap_or(Valor::Nihil)
    }
}

impl<T> From<Vec<T>> for Valor
where
    T: Into<Valor>,
{
    fn from(value: Vec<T>) -> Self {
        Valor::Lista(value.into_iter().map(Into::into).collect())
    }
}

impl<T> From<BTreeMap<String, T>> for Valor
where
    T: Into<Valor>,
{
    fn from(value: BTreeMap<String, T>) -> Self {
        Valor::Tabula(Tabula::new(
            value
                .into_iter()
                .map(|(key, value)| (key, value.into()))
                .collect(),
        ))
    }
}

impl<T> From<HashMap<String, T>> for Valor
where
    T: Into<Valor>,
{
    fn from(value: HashMap<String, T>) -> Self {
        Valor::Tabula(Tabula::new(
            value
                .into_iter()
                .map(|(key, value)| (key, value.into()))
                .collect(),
        ))
    }
}
