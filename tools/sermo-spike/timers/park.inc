    // Only for the timer fixture. Never suspend with the table locked.
    let delay = {
        let mut table = CONVERSATIONS.lock().unwrap();
        let Some(open) = slot(&mut table,handle) else {return};
        match (open.conversation.route(),open.conversation.opener_arguments()) {
            ("tempus:dormiet",[Arg::Int(ms)]) if *ms >= 0 => Some(*ms),
            _ => None,
        }
    };
    if let Some(ms)=delay {
        let resumed=unsafe {super::producer::__faber_clif_v1_producer_yield(arena,ms)};
        assert_eq!(resumed,1);
        let mut table = CONVERSATIONS.lock().unwrap();
        let open=slot(&mut table,handle).unwrap();
        open.conversation.served=Some(Ok(Reply::Unit));
        open.fault=None;
        return;
    }
