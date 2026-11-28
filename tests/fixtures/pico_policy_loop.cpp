// Real Runtime/profile; time, byte delivery and USB completion are synthetic.
#include "hardware/pico_stream/pico_stream.ino"
#include <iostream>
#include <iomanip>
#include <sstream>
#include <string>
struct OfflineBackend {
  pico_stream::Executor& target;
  bool neutral=true,ready_=true;
  std::uint64_t now=0;
  bool defer_next=false;
  std::uint32_t pending_token=0;
  bool ready() const {return ready_;}
  bool neutral_confirmed() const {return neutral;}
  void poll_link(std::uint64_t) {}
  pico_stream::SubmitResult request_neutral(std::uint64_t) {return pico_stream::SubmitResult::Busy;}
  pico_stream::SubmitResult try_submit(std::uint32_t token,const pico_stream::Report&) {
    if(defer_next) {pending_token=token;defer_next=false;}
    else target.complete(token,true,now);
    return pico_stream::SubmitResult::Accepted;
  }
};
int main() {
  pico_stream::Executor target(executor_config(),xr_profile);
  pico_stream::Runtime link(target,12345);
  OfflineBackend output{target};
  std::string line;
  while(std::getline(std::cin,line)) {
    std::istringstream input(line);std::string operation;input>>operation>>output.now;
    if(operation=="feed") {
      std::string bytes;input>>bytes;
      for(std::size_t i=0;i<bytes.size();i+=2)
        link.feed(std::stoul(bytes.substr(i,2),nullptr,16),output.now);
    } else if(operation=="service") link.service(output.now,output);
    else if(operation=="busy") output.ready_=false;
    else if(operation=="ready") output.ready_=true;
    else if(operation=="defer") output.defer_next=true;
    else if(operation=="complete" && output.pending_token) {
      target.complete(output.pending_token,true,output.now);
      output.pending_token=0;
    }
    else return 2;
    while(link.tx_size()) {
      std::cout<<"wire ";
      for(std::size_t i=0;i<link.tx_size();++i)
        std::cout<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(link.tx_data()[i]);
      std::cout<<std::dec<<'\n';link.tx_progress(link.tx_size(),output.now);
    }
    std::cout<<"state "<<target.armed()<<' '<<unsigned(target.fault())<<' '<<target.queued()<<'\n';
  }
}
