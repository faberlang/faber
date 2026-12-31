//! Chunked client request bodies; successful finish returns a pending response handle.
use super::*;

pub(super) fn open(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "http:upload_open";
    let mut opener = opener_from_args(args)?;
    if !opener.body.is_empty()
        || opener.headers.iter().any(|(name, _)| {
            name.eq_ignore_ascii_case("content-length")
                || name.eq_ignore_ascii_case("transfer-encoding")
        })
    {
        return Err(LeafError::invalid_argument(
            ROUTE,
            "upload controls body framing",
        ));
    }
    opener
        .headers
        .push(("Transfer-Encoding".into(), "chunked".into()));
    let stream = send_request(&opener)?;
    Ok(Reply::Int(insert_handle(Handle::ClientUpload { stream })))
}

fn take(id: i64, route: &'static str) -> Result<IoStream, LeafError> {
    with_handles(|map| match map.remove(&id) {
        Some(Handle::ClientUpload { stream }) => Ok(stream),
        Some(other) => {
            map.insert(id, other);
            Err(LeafError::invalid_argument(route, "id is not an upload"))
        }
        None => Err(LeafError::closed(route, "upload closed")),
    })
}

pub(super) fn chunk(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "http:upload_chunk";
    let id = expect_int(ROUTE, args, 0, "upload")?;
    let data = args.get(1).map(body_from_arg).unwrap_or_default();
    if data.len() > DEFAULT_MAX_BODY {
        return Err(LeafError::invalid_argument(ROUTE, "chunk exceeds 1 MiB"));
    }
    let mut stream = take(id, ROUTE)?;
    if !data.is_empty() {
        write_chunk(&mut stream, &data)?;
        stream
            .flush()
            .map_err(|err| LeafError::from_io(ROUTE, "", &err))?;
    }
    with_handles(|map| {
        map.insert(id, Handle::ClientUpload { stream });
    });
    Ok(Reply::Unit)
}

pub(super) fn finish(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "http:upload_finish";
    let id = expect_int(ROUTE, args, 0, "upload")?;
    let mut stream = take(id, ROUTE)?;
    write_chunk(&mut stream, &[])?;
    stream
        .flush()
        .map_err(|err| LeafError::from_io(ROUTE, "", &err))?;
    Ok(Reply::Int(insert_handle(Handle::ClientPending { stream })))
}

#[cfg(test)]
#[path = "http_upload_test.rs"]
mod tests;
