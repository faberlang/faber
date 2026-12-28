        // Narrow blocking control for a single external scalar request.
        if self.route == "@bench/remote:transform" {
            let [Arg::Int(x)] = self.opener.as_slice() else {
                return Err(Fault::closed(LeafErrorKind::InvalidArgument, &self.route));
            };
            let result = crate::tcp_probe::once(u8::try_from(*x).unwrap());
            return Ok(Reply::Int(i64::from(result)));
        }
