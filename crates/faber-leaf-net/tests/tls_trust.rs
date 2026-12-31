//! Exercise the actual HTTPS, TLS and WSS entry points with process-isolated trust settings.
use faber_leaf_net::{Arg, Reply, http, tcp, websocket};
use std::{
    fs,
    io::{Read, Write},
    net::TcpListener,
    path::Path,
    process::Command,
    sync::Arc,
    thread,
};

#[test]
fn tls_trust_environment() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let mut ca_params = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
    ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
    ca_params.key_usages = vec![rcgen::KeyUsagePurpose::KeyCertSign];
    let ca_key = rcgen::KeyPair::generate().unwrap();
    let ca = ca_params.self_signed(&ca_key).unwrap();
    let server_key = rcgen::KeyPair::generate().unwrap();
    let server_params = rcgen::CertificateParams::new(vec!["localhost".into()]).unwrap();
    let server = server_params.signed_by(&server_key, &ca, &ca_key).unwrap();
    fs::write(dir.join("ca.pem"), ca.pem()).unwrap();
    fs::write(dir.join("server.pem"), server.pem()).unwrap();
    fs::write(dir.join("server.key"), server_key.serialize_pem()).unwrap();
    let cert_dir = dir.join("roots");
    fs::create_dir(&cert_dir).unwrap();
    fs::copy(dir.join("ca.pem"), cert_dir.join("ca.pem")).unwrap();
    for mode in ["untrusted", "file", "dir"] {
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", "tls_trust_child", "--nocapture"])
            .env("FABER_TLS_TEST_DIR", dir)
            .env("FABER_TLS_TEST_MODE", mode)
            .env_remove("SSL_CERT_FILE")
            .env_remove("SSL_CERT_DIR");
        match mode {
            "file" => {
                cmd.env("SSL_CERT_FILE", dir.join("ca.pem"));
            }
            "dir" => {
                cmd.env("SSL_CERT_DIR", &cert_dir);
            }
            _ => {
                cmd.env("SSL_CERT_FILE", dir.join("missing.pem"));
            }
        }
        assert!(cmd.status().unwrap().success(), "child mode {mode}");
    }
}

fn server(dir: &Path, protocol: &'static str) -> (u16, thread::JoinHandle<()>) {
    let cert = fs::read(dir.join("server.pem")).unwrap();
    let key = fs::read(dir.join("server.key")).unwrap();
    let certs = rustls_pemfile::certs(&mut cert.as_slice())
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    let key = rustls_pemfile::private_key(&mut key.as_slice())
        .unwrap()
        .unwrap();
    let _ = rustls::crypto::ring::default_provider().install_default();
    let config = Arc::new(
        rustls::ServerConfig::builder()
            .with_no_client_auth()
            .with_single_cert(certs, key)
            .unwrap(),
    );
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let join = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let conn = rustls::ServerConnection::new(config).unwrap();
        let mut tls = rustls::StreamOwned::new(conn, stream);
        match protocol {
            "http" => {
                let mut buf = [0; 4096];
                if tls.read(&mut buf).is_ok() {
                    let _ = tls.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
                    );
                }
            }
            "redirect" => {
                let mut buf = [0; 4096];
                let n = tls.read(&mut buf).unwrap();
                assert!(
                    String::from_utf8_lossy(&buf[..n])
                        .contains("Authorization: Bearer test-secret")
                );
                write!(tls, "HTTP/1.1 302 Found\r\nLocation: http://localhost:{port}/asset\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
            }
            "tcp" => {
                let _ = tls.write_all(b"ok");
            }
            "ws" => {
                if let Ok(mut ws) = tungstenite::accept(tls) {
                    let _ = ws.send(tungstenite::Message::Text("ok".into()));
                }
            }
            _ => unreachable!(),
        }
    });
    (port, join)
}

#[test]
fn tls_trust_child() {
    let Ok(dir) = std::env::var("FABER_TLS_TEST_DIR") else {
        return;
    };
    let mode = std::env::var("FABER_TLS_TEST_MODE").unwrap();
    let trusted = mode != "untrusted";
    let dir = Path::new(&dir);
    let (port, join) = server(dir, "http");
    let result = http::fetch(&format!("https://localhost:{port}/"), &[], 1024);
    if trusted {
        let response = result.unwrap();
        assert_eq!(response.status, 200);
        assert_eq!(response.body, b"ok");
    } else {
        assert!(result.is_err());
    }
    join.join().unwrap();
    if trusted {
        let (port, join) = server(dir, "redirect");
        let err = http::fetch_https(
            &format!("https://localhost:{port}/"),
            &[("Authorization".into(), "Bearer test-secret".into())],
            1024,
        )
        .unwrap_err();
        assert!(format!("{err}").contains("HTTPS required"));
        assert!(!format!("{err}").contains("test-secret"));
        join.join().unwrap();
    }
    let (port, join) = server(dir, "tcp");
    let id = match tcp::serve(
        "caelum:necte",
        &[
            Arg::Str("localhost".into()),
            Arg::Int(port.into()),
            Arg::Bool(true),
        ],
    )
    .unwrap()
    .unwrap()
    {
        Reply::Int(id) => id,
        other => panic!("{other:?}"),
    };
    let result = tcp::serve("caelum:hauri", &[Arg::Int(id)]).unwrap();
    if trusted {
        assert_eq!(result.unwrap(), Reply::Bytes(b"ok".to_vec()));
    } else {
        assert!(result.is_err());
    }
    join.join().unwrap();
    let (port, join) = server(dir, "ws");
    let result = websocket::serve(
        "websocket:connect",
        &[Arg::Str(format!("wss://localhost:{port}/"))],
    )
    .unwrap();
    if trusted {
        let Reply::Int(id) = result.unwrap() else {
            panic!("missing socket")
        };
        assert_eq!(
            websocket::serve("websocket:receive", &[Arg::Int(id)])
                .unwrap()
                .unwrap(),
            Reply::Map(vec![
                ("text".into(), Reply::Str("ok".into())),
                ("done".into(), Reply::Bool(false))
            ])
        );
    } else {
        assert!(result.is_err());
    }
    join.join().unwrap();
    if !trusted {
        let (port, join) = server(dir, "http");
        let ca = Arg::Str(dir.join("ca.pem").to_string_lossy().into_owned());
        let Reply::Int(agent) = http::serve("http:agent", &[Arg::Nil, ca.clone()])
            .unwrap()
            .unwrap()
        else {
            panic!("missing agent")
        };
        let reply = http::serve(
            "http:get",
            &[
                Arg::Int(agent),
                Arg::Str(format!("https://localhost:{port}/")),
            ],
        )
        .unwrap()
        .unwrap();
        let Reply::Map(fields) = reply else {
            panic!("missing response")
        };
        assert!(fields.contains(&("body".into(), Reply::Str("ok".into()))));
        join.join().unwrap();
        let (port, join) = server(dir, "ws");
        let args = [
            Arg::Str(format!("wss://localhost:{port}/")),
            Arg::Str(dir.join("ca.pem").to_string_lossy().into_owned()),
        ];
        assert!(matches!(
            websocket::serve("websocket:connect", &args)
                .unwrap()
                .unwrap(),
            Reply::Int(_)
        ));
        join.join().unwrap();
    } else {
        let (port, join) = server(dir, "http");
        assert!(http::fetch(&format!("https://127.0.0.1:{port}/"), &[], 1024).is_err());
        join.join().unwrap();
    }
}
