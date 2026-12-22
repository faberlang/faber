//! Recursive nominal elements keep real typed zeros in every bounded-list slot.
//!
//! These carriers mirror Rust field boxing: optional links and a leaf variant
//! give recursive zeros a finite representation without leaving spare slots out.

use super::ListaN;
use crate::FaberZero;

#[derive(Clone, Debug, PartialEq, Eq)]
struct Node {
    value: i64,
    children: Box<ListaN<Option<Node>, 2>>,
}

impl FaberZero for Node {
    fn faber_zero() -> Self {
        Self {
            value: i64::faber_zero(),
            children: FaberZero::faber_zero(),
        }
    }
}

fn node(value: i64) -> Node {
    Node {
        value,
        ..Node::faber_zero()
    }
}

fn assert_node_spares<const N: usize>(lista: &ListaN<Node, N>) {
    assert_eq!(lista.live.len(), lista.len());
    assert_eq!(lista.spare.len(), N - lista.len());
    assert_eq!(lista.live.len() + lista.spare.len(), N);
    for zero in &lista.spare {
        assert_eq!(zero.value, 0);
        assert!(zero.children.is_empty());
        assert_eq!(zero.children.spare.len(), 2);
        assert!(zero.children.spare.iter().all(Option::is_none));
        assert!(zero.children.get(0).is_none());
    }
    assert!(lista.get(lista.len()).is_none());
    assert_eq!(lista.iter().count(), lista.len());
}

#[test]
fn recursive_nominal_construction_routes_initialize_all_spare_slots() {
    let source = vec![node(7), node(9)];
    let converted = ListaN::<Node, 4>::try_from_vec(source.clone()).unwrap();
    let routes: [(usize, ListaN<Node, 4>); 12] = [
        (0, ListaN::empty()),
        (0, ListaN::default()),
        (0, ListaN::faber_zero()),
        (0, ListaN::new(Vec::new()).unwrap()),
        (2, ListaN::new(source.clone()).unwrap()),
        (0, ListaN::try_from_vec(Vec::new()).unwrap()),
        (2, ListaN::try_from_vec(source.clone()).unwrap()),
        (2, ListaN::try_from(source.clone()).unwrap()),
        (2, ListaN::try_from_lista(&source).unwrap()),
        (2, ListaN::try_from(source.as_slice()).unwrap()),
        (2, ListaN::try_from(&source).unwrap()),
        (2, converted.clone()),
    ];

    for (expected_len, lista) in routes {
        assert_eq!(lista.len(), expected_len);
        assert_eq!(lista.as_slice(), &source[..expected_len]);
        assert_node_spares(&lista);
    }
}

#[test]
fn recursive_nominal_remove_pop_and_clear_restore_nested_typed_zeros() {
    let mut lista = ListaN::<Node, 4>::try_from_vec(vec![node(7), node(9), node(11)]).unwrap();
    // Live descendants must be discarded, not retained in replacement zeros.
    for item in &mut lista.live[..3] {
        item.children.appende(Some(node(13))).unwrap();
    }

    let removed = lista.remove(1).unwrap();
    assert_eq!(removed.value, 9);
    assert_eq!(removed.children.len(), 1);
    assert_eq!(
        lista
            .as_slice()
            .iter()
            .map(|item| item.value)
            .collect::<Vec<_>>(),
        [7, 11]
    );
    assert_node_spares(&lista);

    assert_eq!(lista.pop().unwrap().value, 11);
    assert_node_spares(&lista);
    lista.clear();
    assert!(lista.is_empty());
    assert_node_spares(&lista);

    assert!(lista.pop().is_none());
    assert!(lista.remove(0).is_none());
    assert_node_spares(&lista);
    lista.appende(node(17)).unwrap();
    assert_eq!(lista.get(0).unwrap().value, 17);
    assert_node_spares(&lista);
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Tree {
    Branch(Box<ListaN<Tree, 2>>),
    Leaf(i64),
}

impl FaberZero for Tree {
    fn faber_zero() -> Self {
        Self::Leaf(i64::faber_zero())
    }
}

fn assert_tree_spares<const N: usize>(lista: &ListaN<Tree, N>) {
    assert_eq!(lista.live.len(), lista.len());
    assert_eq!(lista.spare.len(), N - lista.len());
    assert_eq!(lista.live.len() + lista.spare.len(), N);
    assert!(lista.spare.iter().all(|slot| *slot == Tree::Leaf(0)));
    assert!(lista.get(lista.len()).is_none());
}

#[test]
fn recursive_enum_spares_are_leaf_zeros_at_construction_and_after_shrinking() {
    let mut branch = ListaN::<Tree, 2>::empty();
    assert_tree_spares(&branch);
    branch.appende(Tree::Leaf(23)).unwrap();
    assert_tree_spares(&branch);

    let mut lista = ListaN::<Tree, 3>::empty();
    assert_tree_spares(&lista);
    lista.appende(Tree::Branch(Box::new(branch))).unwrap();
    lista.appende(Tree::Leaf(29)).unwrap();
    assert_tree_spares(&lista);
    assert_tree_spares(&lista.clone());

    assert!(matches!(lista.remove_first(), Some(Tree::Branch(_))));
    assert_tree_spares(&lista);
    assert_eq!(lista.pop(), Some(Tree::Leaf(29)));
    assert_tree_spares(&lista);

    lista.appende(Tree::Leaf(31)).unwrap();
    lista.clear();
    assert!(lista.is_empty());
    assert_tree_spares(&lista);
}
