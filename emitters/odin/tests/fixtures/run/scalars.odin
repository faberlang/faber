package main

import "core:fmt"

main :: proc() {
	fmt.println(3)
	fmt.println("hi")
	fmt.println(10)
	l_neg: i64 = -7
	fmt.println(-4)
	fmt.println(1)
	fmt.println("say \"hi\"\tand\\done")
	l_answer: i64 = 42
	l_greeting: string = "h\U000000e9llo"
	fmt.println(l_answer)
	fmt.println(l_greeting)
}
